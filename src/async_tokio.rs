//! Opt-in Tokio in-process async bridge (`async-tokio` feature).
//!
//! Offloads CPU-intensive OpenGL ES 3.0 ETC1 / ETC2 / EAC encoding and decoding off Tokio's
//! async reactor without blocking `current_thread` or `multi_thread` executors:
//! - With `parallel` enabled *(default)*: dispatches work to a Rayon worker pool (`rayon::spawn`
//!   or a dedicated [`AsyncEncoder`] pool) and bridges completion through a zero-contention
//!   `tokio::sync::oneshot` channel.
//! - Without `parallel`: dispatches work via `tokio::task::spawn_blocking`.
//!
//! Every future returned by [`AsyncEncoder`] and the top-level `*_async` helpers is
//! `Send + 'static` (so it can be passed directly to `tokio::spawn` or `JoinSet`), validates
//! format/length invariants fail-fast before spawning, contains worker panics as
//! [`EncodeError::TaskPanicked`], and propagates future cancellation (`Drop` / `timeout` /
//! `select!`) cooperatively via an atomic flag checked before allocation and per 16-block task
//! batch / block row.

use core::future::Future;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::block::Dimensions;
use crate::decode::{
    decode_format_rgba8_into_cancellable, decode_r11_f32_into_cancellable,
    decode_rg11_f32_into_cancellable,
};
use crate::error::EncodeError;
use crate::format::TextureFormat;
use crate::{
    CancelCheck, EncodeOptions, EncodeStats, encode_format_into_cancellable,
    encode_r11_f32_into_cancellable, encode_rg11_f32_into_cancellable,
};

/// Maximum dedicated Rayon worker thread count accepted by [`AsyncEncoder::with_threads`].
pub const MAX_POOL_THREADS: usize = 1024;

/// Normalizes `options.jobs` for async offloaded execution so nested Rayon pools are never created.
///
/// - `jobs == 1`: preserves strictly sequential per-task execution on a single worker thread.
/// - `jobs == 0` or `jobs > 1`: becomes `0` so the task inherits the active Rayon pool.
#[inline]
const fn normalize_async_jobs(jobs: usize) -> usize {
    if jobs == 1 { 1 } else { 0 }
}

/// Atomic cancellation signal checked cooperatively by offloaded encode/decode loops.
struct AtomicCancel(Arc<AtomicBool>);

impl CancelCheck for AtomicCancel {
    #[inline]
    fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// Drop guard that marks an offloaded codec task cancelled if the awaiting future is dropped
/// before completion.
struct CancelGuard {
    flag: Arc<AtomicBool>,
    armed: bool,
}

impl CancelGuard {
    #[inline]
    fn new(flag: Arc<AtomicBool>) -> Self {
        Self { flag, armed: true }
    }

    #[inline]
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelGuard {
    #[inline]
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, Ordering::Relaxed);
        }
    }
}

#[cfg(feature = "parallel")]
async fn run_offloaded<T, F>(
    pool: Option<Arc<rayon::ThreadPool>>,
    work: F,
) -> Result<T, EncodeError>
where
    T: Send + 'static,
    F: FnOnce(&AtomicCancel) -> Result<T, EncodeError> + Send + 'static,
{
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let mut guard = CancelGuard::new(Arc::clone(&cancel_flag));
    let (tx, rx) = tokio::sync::oneshot::channel::<Result<T, EncodeError>>();

    let task = move || {
        let cancel = AtomicCancel(cancel_flag);
        if tx.is_closed() || cancel.is_cancelled() {
            return;
        }
        let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| work(&cancel)))
            .unwrap_or(Err(EncodeError::TaskPanicked));
        let _ = tx.send(outcome);
    };

    match pool {
        Some(pool) => pool.spawn(task),
        None => rayon::spawn(task),
    }

    let res = match rx.await {
        Ok(inner) => inner,
        Err(_) => Err(EncodeError::TaskCancelled),
    };
    guard.disarm();
    res
}

#[cfg(not(feature = "parallel"))]
async fn run_offloaded<T, F>(work: F) -> Result<T, EncodeError>
where
    T: Send + 'static,
    F: FnOnce(&AtomicCancel) -> Result<T, EncodeError> + Send + 'static,
{
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let mut guard = CancelGuard::new(Arc::clone(&cancel_flag));
    let worker_flag = Arc::clone(&cancel_flag);

    let handle = tokio::task::spawn_blocking(move || {
        let cancel = AtomicCancel(worker_flag);
        if cancel.is_cancelled() {
            return Err(EncodeError::TaskCancelled);
        }
        work(&cancel)
    });

    let res = match handle.await {
        Ok(inner) => inner,
        Err(join_err) if join_err.is_panic() => Err(EncodeError::TaskPanicked),
        Err(_) => Err(EncodeError::TaskCancelled),
    };
    guard.disarm();
    res
}

#[inline]
fn checked_slice_len<T, B: AsRef<[T]>>(buf: &B) -> Result<usize, EncodeError> {
    std::panic::catch_unwind(AssertUnwindSafe(|| buf.as_ref().len()))
        .map_err(|_| EncodeError::TaskPanicked)
}

#[inline]
fn validate_f32_alloc(sample_len: usize, dims: Dimensions) -> Result<(), EncodeError> {
    sample_len
        .checked_mul(core::mem::size_of::<f32>())
        .filter(|&b| isize::try_from(b).is_ok())
        .map(|_| ())
        .ok_or(EncodeError::DimensionsOverflow {
            width: dims.width(),
            height: dims.height(),
        })
}

/// Reusable async handle that offloads ETC1/ETC2/EAC encoding and decoding to a Rayon pool
/// (when `parallel` is enabled) or Tokio's blocking pool (when `parallel` is disabled).
///
/// Cloning [`AsyncEncoder`] is cheap (`Arc` clone when backed by a dedicated pool). Every
/// method clones its pool handle up front so the returned `Future` is `Send + 'static` and
/// does not borrow `&self` across `.await` points.
#[derive(Debug, Clone, Default)]
pub struct AsyncEncoder {
    #[cfg(feature = "parallel")]
    pool: Option<Arc<rayon::ThreadPool>>,
}

impl AsyncEncoder {
    /// Creates an [`AsyncEncoder`] targeting the global Rayon pool (when `parallel` is enabled)
    /// or Tokio's blocking pool (when `parallel` is disabled).
    #[must_use]
    pub const fn global() -> Self {
        Self {
            #[cfg(feature = "parallel")]
            pool: None,
        }
    }

    /// Creates an [`AsyncEncoder`] bound to a caller-supplied Rayon thread pool.
    #[cfg(feature = "parallel")]
    #[must_use]
    pub fn from_pool(pool: Arc<rayon::ThreadPool>) -> Self {
        Self { pool: Some(pool) }
    }

    /// Creates an [`AsyncEncoder`] backed by a dedicated Rayon thread pool with `num_threads`
    /// workers named `"etc2-rs-worker-{idx}"`.
    ///
    /// # Errors
    /// Returns [`EncodeError::ThreadPoolBuild`] if `num_threads == 0`,
    /// `num_threads > MAX_POOL_THREADS`, or OS thread pool creation fails.
    #[cfg(feature = "parallel")]
    pub fn with_threads(num_threads: usize) -> Result<Self, EncodeError> {
        if num_threads == 0 || num_threads > MAX_POOL_THREADS {
            return Err(EncodeError::ThreadPoolBuild(format!(
                "invalid worker thread count {num_threads}: must be in 1..={MAX_POOL_THREADS}"
            )));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .thread_name(|idx| format!("etc2-rs-worker-{idx}"))
            .build()
            .map_err(|e| EncodeError::ThreadPoolBuild(e.to_string()))?;
        Ok(Self {
            pool: Some(Arc::new(pool)),
        })
    }

    /// Returns the dedicated Rayon thread pool bound to this encoder, or `None` if targeting the
    /// global pool.
    #[cfg(feature = "parallel")]
    #[must_use]
    pub fn pool(&self) -> Option<&Arc<rayon::ThreadPool>> {
        self.pool.as_ref()
    }

    /// Asynchronously encodes tightly packed RGBA8 pixels in any of the 11 OpenGL ES 3.0
    /// [`TextureFormat`]s.
    ///
    /// `rgba.as_ref()` may be called once during fail-fast pre-dispatch validation before spawning
    /// and again on the worker thread during encoding.
    ///
    /// # Errors
    /// Resolves to [`EncodeError::InputSizeMismatch`], [`EncodeError::TaskCancelled`], or
    /// [`EncodeError::TaskPanicked`].
    pub fn encode_format<B>(
        &self,
        rgba: B,
        dims: Dimensions,
        format: TextureFormat,
        options: EncodeOptions,
    ) -> impl Future<Output = Result<(Vec<u8>, EncodeStats), EncodeError>> + Send + 'static + use<B>
    where
        B: AsRef<[u8]> + Send + 'static,
    {
        #[cfg(feature = "parallel")]
        let pool = self.pool.clone();
        let options = options.with_jobs(normalize_async_jobs(options.jobs));

        async move {
            let expected_in = dims.rgba_byte_len();
            let actual_in = checked_slice_len(&rgba)?;
            if actual_in != expected_in {
                return Err(EncodeError::InputSizeMismatch {
                    expected: expected_in,
                    actual: actual_in,
                });
            }

            let work = move |cancel: &AtomicCancel| {
                if cancel.is_cancelled() {
                    return Err(EncodeError::TaskCancelled);
                }
                let slice = rgba.as_ref();
                if slice.len() != expected_in {
                    return Err(EncodeError::InputSizeMismatch {
                        expected: expected_in,
                        actual: slice.len(),
                    });
                }
                let mut out = vec![0u8; dims.encoded_byte_len_for(format)];
                let stats = encode_format_into_cancellable(
                    slice, dims, format, &options, &mut out, cancel,
                )?;
                Ok((out, stats))
            };

            #[cfg(feature = "parallel")]
            {
                run_offloaded(pool, work).await
            }
            #[cfg(not(feature = "parallel"))]
            {
                run_offloaded(work).await
            }
        }
    }

    /// Asynchronously encodes tightly packed RGBA8 pixels into `GL_COMPRESSED_RGBA8_ETC2_EAC`.
    ///
    /// # Errors
    /// Resolves to [`EncodeError::InputSizeMismatch`], [`EncodeError::TaskCancelled`], or
    /// [`EncodeError::TaskPanicked`].
    pub fn encode_rgba8<B>(
        &self,
        rgba: B,
        dims: Dimensions,
        options: EncodeOptions,
    ) -> impl Future<Output = Result<(Vec<u8>, EncodeStats), EncodeError>> + Send + 'static + use<B>
    where
        B: AsRef<[u8]> + Send + 'static,
    {
        self.encode_format(rgba, dims, TextureFormat::Rgba8, options)
    }

    /// Asynchronously encodes normalized single-channel `f32` samples into `R11` or `SIGNED_R11`.
    ///
    /// # Errors
    /// Resolves to [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`],
    /// [`EncodeError::TaskCancelled`], or [`EncodeError::TaskPanicked`].
    pub fn encode_r11_f32<B>(
        &self,
        samples: B,
        dims: Dimensions,
        format: TextureFormat,
        options: EncodeOptions,
    ) -> impl Future<Output = Result<(Vec<u8>, EncodeStats), EncodeError>> + Send + 'static + use<B>
    where
        B: AsRef<[f32]> + Send + 'static,
    {
        #[cfg(feature = "parallel")]
        let pool = self.pool.clone();
        let options = options.with_jobs(normalize_async_jobs(options.jobs));

        async move {
            if !matches!(format, TextureFormat::R11 | TextureFormat::SignedR11) {
                return Err(EncodeError::UnsupportedFormat {
                    format: format.canonical_name().to_owned(),
                });
            }
            let expected_in = dims.r11_sample_len();
            let actual_in = checked_slice_len(&samples)?;
            if actual_in != expected_in {
                return Err(EncodeError::InputSizeMismatch {
                    expected: expected_in,
                    actual: actual_in,
                });
            }

            let work = move |cancel: &AtomicCancel| {
                if cancel.is_cancelled() {
                    return Err(EncodeError::TaskCancelled);
                }
                let slice = samples.as_ref();
                if slice.len() != expected_in {
                    return Err(EncodeError::InputSizeMismatch {
                        expected: expected_in,
                        actual: slice.len(),
                    });
                }
                let mut out = vec![0u8; dims.encoded_byte_len_for(format)];
                let stats = encode_r11_f32_into_cancellable(
                    slice, dims, format, &options, &mut out, cancel,
                )?;
                Ok((out, stats))
            };

            #[cfg(feature = "parallel")]
            {
                run_offloaded(pool, work).await
            }
            #[cfg(not(feature = "parallel"))]
            {
                run_offloaded(work).await
            }
        }
    }

    /// Asynchronously encodes interleaved normalized two-channel `f32` samples into `RG11` or
    /// `SIGNED_RG11`.
    ///
    /// # Errors
    /// Resolves to [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`],
    /// [`EncodeError::TaskCancelled`], or [`EncodeError::TaskPanicked`].
    pub fn encode_rg11_f32<B>(
        &self,
        samples: B,
        dims: Dimensions,
        format: TextureFormat,
        options: EncodeOptions,
    ) -> impl Future<Output = Result<(Vec<u8>, EncodeStats), EncodeError>> + Send + 'static + use<B>
    where
        B: AsRef<[f32]> + Send + 'static,
    {
        #[cfg(feature = "parallel")]
        let pool = self.pool.clone();
        let options = options.with_jobs(normalize_async_jobs(options.jobs));

        async move {
            if !matches!(format, TextureFormat::Rg11 | TextureFormat::SignedRg11) {
                return Err(EncodeError::UnsupportedFormat {
                    format: format.canonical_name().to_owned(),
                });
            }
            let expected_in = dims.rg11_sample_len();
            let actual_in = checked_slice_len(&samples)?;
            if actual_in != expected_in {
                return Err(EncodeError::InputSizeMismatch {
                    expected: expected_in,
                    actual: actual_in,
                });
            }

            let work = move |cancel: &AtomicCancel| {
                if cancel.is_cancelled() {
                    return Err(EncodeError::TaskCancelled);
                }
                let slice = samples.as_ref();
                if slice.len() != expected_in {
                    return Err(EncodeError::InputSizeMismatch {
                        expected: expected_in,
                        actual: slice.len(),
                    });
                }
                let mut out = vec![0u8; dims.encoded_byte_len_for(format)];
                let stats = encode_rg11_f32_into_cancellable(
                    slice, dims, format, &options, &mut out, cancel,
                )?;
                Ok((out, stats))
            };

            #[cfg(feature = "parallel")]
            {
                run_offloaded(pool, work).await
            }
            #[cfg(not(feature = "parallel"))]
            {
                run_offloaded(work).await
            }
        }
    }

    /// Asynchronously decodes raw compressed mip-0 blocks of any [`TextureFormat`] into packed
    /// RGBA8 pixels (`width * height * 4`).
    ///
    /// # Errors
    /// Resolves to [`EncodeError::InputSizeMismatch`], [`EncodeError::TaskCancelled`], or
    /// [`EncodeError::TaskPanicked`].
    pub fn decode_format_rgba8<B>(
        &self,
        blocks: B,
        dims: Dimensions,
        format: TextureFormat,
    ) -> impl Future<Output = Result<Vec<u8>, EncodeError>> + Send + 'static + use<B>
    where
        B: AsRef<[u8]> + Send + 'static,
    {
        #[cfg(feature = "parallel")]
        let pool = self.pool.clone();

        async move {
            let expected_in = dims.encoded_byte_len_for(format);
            let actual_in = checked_slice_len(&blocks)?;
            if actual_in != expected_in {
                return Err(EncodeError::InputSizeMismatch {
                    expected: expected_in,
                    actual: actual_in,
                });
            }

            let work = move |cancel: &AtomicCancel| {
                if cancel.is_cancelled() {
                    return Err(EncodeError::TaskCancelled);
                }
                let slice = blocks.as_ref();
                if slice.len() != expected_in {
                    return Err(EncodeError::InputSizeMismatch {
                        expected: expected_in,
                        actual: slice.len(),
                    });
                }
                let mut out = vec![0u8; dims.rgba_byte_len()];
                decode_format_rgba8_into_cancellable(slice, dims, format, &mut out, cancel)?;
                Ok(out)
            };

            #[cfg(feature = "parallel")]
            {
                run_offloaded(pool, work).await
            }
            #[cfg(not(feature = "parallel"))]
            {
                run_offloaded(work).await
            }
        }
    }

    /// Asynchronously decodes raw `ETC2_RGBA8_EAC` mip-0 blocks into packed RGBA8 pixels.
    ///
    /// # Errors
    /// Resolves to [`EncodeError::InputSizeMismatch`], [`EncodeError::TaskCancelled`], or
    /// [`EncodeError::TaskPanicked`].
    pub fn decode_rgba8<B>(
        &self,
        blocks: B,
        dims: Dimensions,
    ) -> impl Future<Output = Result<Vec<u8>, EncodeError>> + Send + 'static + use<B>
    where
        B: AsRef<[u8]> + Send + 'static,
    {
        self.decode_format_rgba8(blocks, dims, TextureFormat::Rgba8)
    }

    /// Asynchronously decodes raw `R11` or `SIGNED_R11` mip-0 blocks into normalized `f32`
    /// samples (`width * height`).
    ///
    /// # Errors
    /// Resolves to [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`],
    /// [`EncodeError::DimensionsOverflow`], [`EncodeError::TaskCancelled`], or
    /// [`EncodeError::TaskPanicked`].
    pub fn decode_r11_f32<B>(
        &self,
        blocks: B,
        dims: Dimensions,
        format: TextureFormat,
    ) -> impl Future<Output = Result<Vec<f32>, EncodeError>> + Send + 'static + use<B>
    where
        B: AsRef<[u8]> + Send + 'static,
    {
        #[cfg(feature = "parallel")]
        let pool = self.pool.clone();

        async move {
            if !matches!(format, TextureFormat::R11 | TextureFormat::SignedR11) {
                return Err(EncodeError::UnsupportedFormat {
                    format: format.canonical_name().to_owned(),
                });
            }
            let sample_len = dims.r11_sample_len();
            validate_f32_alloc(sample_len, dims)?;
            let expected_in = dims.encoded_byte_len_for(format);
            let actual_in = checked_slice_len(&blocks)?;
            if actual_in != expected_in {
                return Err(EncodeError::InputSizeMismatch {
                    expected: expected_in,
                    actual: actual_in,
                });
            }

            let work = move |cancel: &AtomicCancel| {
                if cancel.is_cancelled() {
                    return Err(EncodeError::TaskCancelled);
                }
                let slice = blocks.as_ref();
                if slice.len() != expected_in {
                    return Err(EncodeError::InputSizeMismatch {
                        expected: expected_in,
                        actual: slice.len(),
                    });
                }
                let mut out = vec![0.0f32; sample_len];
                decode_r11_f32_into_cancellable(slice, dims, format, &mut out, cancel)?;
                Ok(out)
            };

            #[cfg(feature = "parallel")]
            {
                run_offloaded(pool, work).await
            }
            #[cfg(not(feature = "parallel"))]
            {
                run_offloaded(work).await
            }
        }
    }

    /// Asynchronously decodes raw `RG11` or `SIGNED_RG11` mip-0 blocks into interleaved
    /// normalized `f32` samples (`width * height * 2`).
    ///
    /// # Errors
    /// Resolves to [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`],
    /// [`EncodeError::DimensionsOverflow`], [`EncodeError::TaskCancelled`], or
    /// [`EncodeError::TaskPanicked`].
    pub fn decode_rg11_f32<B>(
        &self,
        blocks: B,
        dims: Dimensions,
        format: TextureFormat,
    ) -> impl Future<Output = Result<Vec<f32>, EncodeError>> + Send + 'static + use<B>
    where
        B: AsRef<[u8]> + Send + 'static,
    {
        #[cfg(feature = "parallel")]
        let pool = self.pool.clone();

        async move {
            if !matches!(format, TextureFormat::Rg11 | TextureFormat::SignedRg11) {
                return Err(EncodeError::UnsupportedFormat {
                    format: format.canonical_name().to_owned(),
                });
            }
            let sample_len = dims.rg11_sample_len();
            validate_f32_alloc(sample_len, dims)?;
            let expected_in = dims.encoded_byte_len_for(format);
            let actual_in = checked_slice_len(&blocks)?;
            if actual_in != expected_in {
                return Err(EncodeError::InputSizeMismatch {
                    expected: expected_in,
                    actual: actual_in,
                });
            }

            let work = move |cancel: &AtomicCancel| {
                if cancel.is_cancelled() {
                    return Err(EncodeError::TaskCancelled);
                }
                let slice = blocks.as_ref();
                if slice.len() != expected_in {
                    return Err(EncodeError::InputSizeMismatch {
                        expected: expected_in,
                        actual: slice.len(),
                    });
                }
                let mut out = vec![0.0f32; sample_len];
                decode_rg11_f32_into_cancellable(slice, dims, format, &mut out, cancel)?;
                Ok(out)
            };

            #[cfg(feature = "parallel")]
            {
                run_offloaded(pool, work).await
            }
            #[cfg(not(feature = "parallel"))]
            {
                run_offloaded(work).await
            }
        }
    }
}

/// Asynchronously encodes tightly packed RGBA8 pixels in any of the 11 OpenGL ES 3.0
/// [`TextureFormat`]s using [`AsyncEncoder::global`].
///
/// # Errors
/// Resolves to [`EncodeError::InputSizeMismatch`], [`EncodeError::TaskCancelled`], or
/// [`EncodeError::TaskPanicked`].
pub fn encode_format_async<B>(
    rgba: B,
    dims: Dimensions,
    format: TextureFormat,
    options: EncodeOptions,
) -> impl Future<Output = Result<(Vec<u8>, EncodeStats), EncodeError>> + Send + 'static + use<B>
where
    B: AsRef<[u8]> + Send + 'static,
{
    AsyncEncoder::global().encode_format(rgba, dims, format, options)
}

/// Asynchronously encodes tightly packed RGBA8 pixels into `GL_COMPRESSED_RGBA8_ETC2_EAC` using
/// [`AsyncEncoder::global`].
///
/// # Errors
/// Resolves to [`EncodeError::InputSizeMismatch`], [`EncodeError::TaskCancelled`], or
/// [`EncodeError::TaskPanicked`].
pub fn encode_rgba8_async<B>(
    rgba: B,
    dims: Dimensions,
    options: EncodeOptions,
) -> impl Future<Output = Result<(Vec<u8>, EncodeStats), EncodeError>> + Send + 'static + use<B>
where
    B: AsRef<[u8]> + Send + 'static,
{
    AsyncEncoder::global().encode_rgba8(rgba, dims, options)
}

/// Asynchronously encodes normalized single-channel `f32` samples into `R11` or `SIGNED_R11`
/// using [`AsyncEncoder::global`].
///
/// # Errors
/// Resolves to [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`],
/// [`EncodeError::TaskCancelled`], or [`EncodeError::TaskPanicked`].
pub fn encode_r11_f32_async<B>(
    samples: B,
    dims: Dimensions,
    format: TextureFormat,
    options: EncodeOptions,
) -> impl Future<Output = Result<(Vec<u8>, EncodeStats), EncodeError>> + Send + 'static + use<B>
where
    B: AsRef<[f32]> + Send + 'static,
{
    AsyncEncoder::global().encode_r11_f32(samples, dims, format, options)
}

/// Asynchronously encodes interleaved normalized two-channel `f32` samples into `RG11` or
/// `SIGNED_RG11` using [`AsyncEncoder::global`].
///
/// # Errors
/// Resolves to [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`],
/// [`EncodeError::TaskCancelled`], or [`EncodeError::TaskPanicked`].
pub fn encode_rg11_f32_async<B>(
    samples: B,
    dims: Dimensions,
    format: TextureFormat,
    options: EncodeOptions,
) -> impl Future<Output = Result<(Vec<u8>, EncodeStats), EncodeError>> + Send + 'static + use<B>
where
    B: AsRef<[f32]> + Send + 'static,
{
    AsyncEncoder::global().encode_rg11_f32(samples, dims, format, options)
}

/// Asynchronously decodes raw compressed mip-0 blocks of any [`TextureFormat`] into packed RGBA8
/// pixels using [`AsyncEncoder::global`].
///
/// # Errors
/// Resolves to [`EncodeError::InputSizeMismatch`], [`EncodeError::TaskCancelled`], or
/// [`EncodeError::TaskPanicked`].
pub fn decode_format_rgba8_async<B>(
    blocks: B,
    dims: Dimensions,
    format: TextureFormat,
) -> impl Future<Output = Result<Vec<u8>, EncodeError>> + Send + 'static + use<B>
where
    B: AsRef<[u8]> + Send + 'static,
{
    AsyncEncoder::global().decode_format_rgba8(blocks, dims, format)
}

/// Asynchronously decodes raw `ETC2_RGBA8_EAC` mip-0 blocks into packed RGBA8 pixels using
/// [`AsyncEncoder::global`].
///
/// # Errors
/// Resolves to [`EncodeError::InputSizeMismatch`], [`EncodeError::TaskCancelled`], or
/// [`EncodeError::TaskPanicked`].
pub fn decode_rgba8_async<B>(
    blocks: B,
    dims: Dimensions,
) -> impl Future<Output = Result<Vec<u8>, EncodeError>> + Send + 'static + use<B>
where
    B: AsRef<[u8]> + Send + 'static,
{
    AsyncEncoder::global().decode_rgba8(blocks, dims)
}

/// Asynchronously decodes raw `R11` or `SIGNED_R11` mip-0 blocks into normalized `f32` samples
/// using [`AsyncEncoder::global`].
///
/// # Errors
/// Resolves to [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`],
/// [`EncodeError::DimensionsOverflow`], [`EncodeError::TaskCancelled`], or
/// [`EncodeError::TaskPanicked`].
pub fn decode_r11_f32_async<B>(
    blocks: B,
    dims: Dimensions,
    format: TextureFormat,
) -> impl Future<Output = Result<Vec<f32>, EncodeError>> + Send + 'static + use<B>
where
    B: AsRef<[u8]> + Send + 'static,
{
    AsyncEncoder::global().decode_r11_f32(blocks, dims, format)
}

/// Asynchronously decodes raw `RG11` or `SIGNED_RG11` mip-0 blocks into interleaved normalized
/// `f32` samples using [`AsyncEncoder::global`].
///
/// # Errors
/// Resolves to [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`],
/// [`EncodeError::DimensionsOverflow`], [`EncodeError::TaskCancelled`], or
/// [`EncodeError::TaskPanicked`].
pub fn decode_rg11_f32_async<B>(
    blocks: B,
    dims: Dimensions,
    format: TextureFormat,
) -> impl Future<Output = Result<Vec<f32>, EncodeError>> + Send + 'static + use<B>
where
    B: AsRef<[u8]> + Send + 'static,
{
    AsyncEncoder::global().decode_rg11_f32(blocks, dims, format)
}
