//! Pure-Rust OpenGL ES 3.0 ETC1 / ETC2 / EAC encoder, spec-exact decoder,
//! Khronos KTX v1 container writer/reader, and `EtcTool`-compatible CLI covering all 11 formats.
//!
//! # Supported Formats
//! - `ETC1` (`GL_ETC1_RGB8_OES`, 8 B/block)
//! - `RGB8` / `SRGB8` (`GL_COMPRESSED_RGB8_ETC2` / `GL_COMPRESSED_SRGB8_ETC2`, 8 B/block)
//! - `RGBA8` / `SRGBA8` (`GL_COMPRESSED_RGBA8_ETC2_EAC` / `GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC`, 16 B/block)
//! - `RGB8A1` / `SRGB8A1` (`GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2` / `SRGB8_PUNCHTHROUGH_ALPHA1_ETC2`, 8 B/block)
//! - `R11` / `SIGNED_R11` (`GL_COMPRESSED_R11_EAC` / `GL_COMPRESSED_SIGNED_R11_EAC`, 8 B/block)
//! - `RG11` / `SIGNED_RG11` (`GL_COMPRESSED_RG11_EAC` / `GL_COMPRESSED_SIGNED_RG11_EAC`, 16 B/block)
//!
//! # Features
//! - `parallel` *(default)*: Lock-free batched Rayon multi-threaded block encoding (`jobs != 1`).
//! - `png` *(enabled by `cli`)*: PNG decoding/encoding normalized to RGBA8.
//! - `cli` *(default)*: `etctool-rs` binary supporting drop-in `EtcTool` flags, `decode`, and
//!   zero-overhead raw RGBA8 streaming.
//! - `async-tokio` *(opt-in)*: Non-blocking Tokio async bridge ([`AsyncEncoder`] and `*_async`
//!   helpers) with cooperative cancellation and panic containment.
//!
//! # Example
//! ```
//! use etc2_rs::{Dimensions, EncodeOptions, decode_rgba8, encode_rgba8};
//!
//! let dims = Dimensions::new(8, 8).expect("valid dimensions");
//! let rgba = vec![128u8; dims.rgba_byte_len()];
//! let (blocks, stats) = encode_rgba8(&rgba, dims, &EncodeOptions::default())
//!     .expect("encoding succeeds");
//! assert_eq!(stats.blocks_total, 4);
//! let decoded = decode_rgba8(&blocks, dims).expect("decoding succeeds");
//! assert_eq!(decoded.len(), rgba.len());
//! ```

#![forbid(unsafe_code)]

#[cfg(all(doctest, feature = "async-tokio"))]
#[doc = include_str!("../README.md")]
#[allow(dead_code)]
struct ReadmeDoctests;

#[cfg(feature = "async-tokio")]
pub mod async_tokio;
pub mod block;
#[cfg(feature = "cli")]
pub mod cli;
pub mod decode;
mod eac;
pub mod error;
mod etc2_rgb;
pub mod format;
pub mod ktx;

#[cfg(feature = "async-tokio")]
pub use async_tokio::{
    AsyncEncoder, MAX_POOL_THREADS, decode_format_rgba8_async, decode_r11_f32_async,
    decode_rg11_f32_async, decode_rgba8_async, encode_format_async, encode_r11_f32_async,
    encode_rg11_f32_async, encode_rgba8_async,
};
pub use block::{Block4x4, BlockWeights, Dimensions, ErrorMetric};
pub use decode::{
    decode_block, decode_etc1_block, decode_format_rgba8, decode_format_rgba8_into,
    decode_r11_block_raw, decode_r11_f32, decode_r11_f32_into, decode_rg11_f32,
    decode_rg11_f32_into, decode_rgb8_block, decode_rgb8a1_block, decode_rgba8, decode_rgba8_into,
    decode_signed_r11_block_raw,
};
pub use error::{EncodeError, KtxError};
pub use format::{
    GL_COMPRESSED_R11_EAC, GL_COMPRESSED_RG11_EAC, GL_COMPRESSED_RGB8_ETC2,
    GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2, GL_COMPRESSED_RGBA8_ETC2_EAC,
    GL_COMPRESSED_SIGNED_R11_EAC, GL_COMPRESSED_SIGNED_RG11_EAC,
    GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC, GL_COMPRESSED_SRGB8_ETC2,
    GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2, GL_ETC1_RGB8_OES, GL_RED, GL_RG, GL_RGB, GL_RGBA,
    SRGB_TO_LINEAR_F32, TextureFormat, srgb_u8_to_linear_f32,
};
pub use ktx::{KTX1_MAGIC, KtxTexture, read_ktx_v1, write_ktx_v1, write_ktx_v1_format};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Number of 4x4 blocks encoded per Rayon task batch to amortize scheduling overhead.
#[cfg(feature = "parallel")]
const BLOCKS_PER_TASK: usize = 16;

/// Minimum total block count before dispatching across Rayon worker threads.
#[cfg(feature = "parallel")]
const PARALLEL_MIN_BLOCKS: usize = 256;

/// Compression effort level in the inclusive range `0..=100`.
///
/// Effort tiers:
/// - `0..=15`: Ultra-fast search.
/// - `16..=34`: Fast multi-mode search with modifier refit.
/// - `35..=59` *(default `40`)*: Balanced production tier (>= 38 dB RGB, >= 49 dB Alpha).
/// - `60..=84`: High-quality deep refinement.
/// - `85..=100`: Exhaustive archival search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Effort(u8);

impl Effort {
    /// Fast preset (`10`).
    pub const FAST: Self = Self(10);
    /// Default balanced production preset (`40`).
    pub const DEFAULT: Self = Self(40);
    /// High-quality preset (`70`).
    pub const HIGH: Self = Self(70);
    /// Maximum archival effort preset (`100`).
    pub const MAX: Self = Self(100);

    /// Creates a validated [`Effort`] in `0..=100`.
    ///
    /// # Errors
    /// Returns [`EncodeError::InvalidEffort`] if `value > 100`.
    pub const fn new(value: u8) -> Result<Self, EncodeError> {
        if value > 100 {
            return Err(EncodeError::InvalidEffort { effort: value });
        }
        Ok(Self(value))
    }

    /// Creates an [`Effort`] clamped into `0..=100`.
    #[must_use]
    #[inline]
    pub const fn clamped(value: u8) -> Self {
        if value > 100 { Self(100) } else { Self(value) }
    }

    /// Returns the numeric effort value (`0..=100`).
    #[must_use]
    #[inline]
    pub const fn value(self) -> u8 {
        self.0
    }
}

impl Default for Effort {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The five OpenGL ES 3.0 ETC2 RGB block encoding modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RgbMode {
    /// ETC1 Individual mode (`diff = 0`, two 4-bit subblock bases).
    Individual,
    /// ETC1/ETC2 Differential mode (`diff = 1`, 5-bit base + 3-bit signed delta).
    Differential,
    /// ETC2 T-mode (`diff = 1`, `r1 + dr` overflow; 1 isolated paint color + 3-level ramp).
    T,
    /// ETC2 H-mode (`diff = 1`, `g1 + dg` overflow; two pairs at `±d`).
    H,
    /// ETC2 Planar mode (`diff = 1`, `b1 + db` overflow; 6/7/6-bit bilinear gradient).
    Planar,
}

/// Configuration options controlling ETC2 block encoding quality, error metric, and parallelism.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeOptions {
    /// Search effort (`0..=100`, default `40`).
    pub effort: Effort,
    /// RGB error metric minimized per 4x4 block (default [`ErrorMetric::Rec709Alpha`]).
    pub metric: ErrorMetric,
    /// Worker thread count (`0` = automatic/active pool, `1` = strictly sequential, `> 1` = dedicated pool).
    pub jobs: usize,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            effort: Effort::DEFAULT,
            metric: ErrorMetric::Rec709Alpha,
            jobs: 0,
        }
    }
}

impl EncodeOptions {
    /// Sets the compression [`Effort`].
    #[must_use]
    pub const fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Sets the [`ErrorMetric`].
    #[must_use]
    pub const fn with_metric(mut self, metric: ErrorMetric) -> Self {
        self.metric = metric;
        self
    }

    /// Sets the worker thread count (`0` = auto/active pool, `1` = sequential, `> 1` = dedicated pool).
    #[must_use]
    pub const fn with_jobs(mut self, jobs: usize) -> Self {
        self.jobs = jobs;
        self
    }
}

/// Aggregate per-mode and fast-path block counters collected lock-free during encoding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EncodeStats {
    /// Total 4x4 blocks encoded.
    pub blocks_total: usize,
    /// Blocks encoded in ETC2 Individual mode.
    pub individual_blocks: usize,
    /// Blocks encoded in ETC2 Differential mode.
    pub differential_blocks: usize,
    /// Blocks encoded in ETC2 T-mode.
    pub t_blocks: usize,
    /// Blocks encoded in ETC2 H-mode.
    pub h_blocks: usize,
    /// Blocks encoded in ETC2 Planar mode.
    pub planar_blocks: usize,
    /// Blocks handled by the solid-RGB fast path.
    pub solid_rgb_blocks: usize,
    /// Blocks handled by the constant-alpha / constant-R11 EAC fast path.
    pub constant_alpha_blocks: usize,
}

impl EncodeStats {
    /// Returns the number of blocks encoded with `mode`.
    #[must_use]
    pub const fn count_for_mode(&self, mode: RgbMode) -> usize {
        match mode {
            RgbMode::Individual => self.individual_blocks,
            RgbMode::Differential => self.differential_blocks,
            RgbMode::T => self.t_blocks,
            RgbMode::H => self.h_blocks,
            RgbMode::Planar => self.planar_blocks,
        }
    }

    #[inline]
    fn record(&mut self, mode: RgbMode, solid_rgb: bool, const_alpha: bool) {
        self.blocks_total += 1;
        match mode {
            RgbMode::Individual => self.individual_blocks += 1,
            RgbMode::Differential => self.differential_blocks += 1,
            RgbMode::T => self.t_blocks += 1,
            RgbMode::H => self.h_blocks += 1,
            RgbMode::Planar => self.planar_blocks += 1,
        }
        if solid_rgb {
            self.solid_rgb_blocks += 1;
        }
        if const_alpha {
            self.constant_alpha_blocks += 1;
        }
    }

    #[inline]
    fn record_r11(&mut self, const_eac: bool) {
        self.blocks_total += 1;
        if const_eac {
            self.constant_alpha_blocks += 1;
        }
    }

    #[cfg(feature = "parallel")]
    #[inline]
    fn merge(self, other: Self) -> Self {
        Self {
            blocks_total: self.blocks_total + other.blocks_total,
            individual_blocks: self.individual_blocks + other.individual_blocks,
            differential_blocks: self.differential_blocks + other.differential_blocks,
            t_blocks: self.t_blocks + other.t_blocks,
            h_blocks: self.h_blocks + other.h_blocks,
            planar_blocks: self.planar_blocks + other.planar_blocks,
            solid_rgb_blocks: self.solid_rgb_blocks + other.solid_rgb_blocks,
            constant_alpha_blocks: self.constant_alpha_blocks + other.constant_alpha_blocks,
        }
    }
}

/// Classifies the OpenGL ES 3.0 ETC2 RGB mode stored in bytes `8..16` of a 16-byte
/// `ETC2_RGBA8_EAC` block.
#[must_use]
pub fn classify_block_mode(block: &[u8; 16]) -> RgbMode {
    let rgb = [
        block[8], block[9], block[10], block[11], block[12], block[13], block[14], block[15],
    ];
    etc2_rgb::classify_rgb_mode(rgb)
}

/// Classifies the OpenGL ES 3.0 ETC1/ETC2 RGB mode stored in an 8-byte RGB block according to
/// `format` (handling `Etc1` 2-mode, standard 5-mode, and `Rgb8A1`/`Srgb8A1` punch-through rules).
#[must_use]
pub fn classify_rgb_block_mode(block: &[u8; 8], format: TextureFormat) -> RgbMode {
    etc2_rgb::classify_rgb_mode_for_format(*block, format)
}

#[inline]
fn encode_block_detailed(
    block: &Block4x4,
    options: &EncodeOptions,
) -> ([u8; 16], RgbMode, bool, bool) {
    let effort = options.effort.value();
    let (eac_bytes, const_alpha) = eac::encode_eac_alpha(&block.a, effort);
    let weights = BlockWeights::from_block(block, options.metric);
    let (rgb_bytes, mode, solid_rgb) = etc2_rgb::encode_rgb_for_format(
        block,
        &weights,
        TextureFormat::Rgba8,
        options.metric,
        effort,
    );

    let out = [
        eac_bytes[0],
        eac_bytes[1],
        eac_bytes[2],
        eac_bytes[3],
        eac_bytes[4],
        eac_bytes[5],
        eac_bytes[6],
        eac_bytes[7],
        rgb_bytes[0],
        rgb_bytes[1],
        rgb_bytes[2],
        rgb_bytes[3],
        rgb_bytes[4],
        rgb_bytes[5],
        rgb_bytes[6],
        rgb_bytes[7],
    ];
    (out, mode, solid_rgb, const_alpha)
}

/// Encodes a single 4x4 column-major RGBA8 block into 16 bytes of `ETC2_RGBA8_EAC`
/// and returns the selected [`RgbMode`].
#[must_use]
pub fn encode_block(block: &Block4x4, options: &EncodeOptions) -> ([u8; 16], RgbMode) {
    let (bytes, mode, _, _) = encode_block_detailed(block, options);
    (bytes, mode)
}

/// Internal zero-cost cancellation check hook monomorphized across sync (`NeverCancel`) and
/// async (`AtomicCancel`) codec loops.
pub(crate) trait CancelCheck: Sync {
    /// Returns `true` if the operation has been cancelled and should abort promptly.
    fn is_cancelled(&self) -> bool;
}

/// Zero-sized no-op cancellation hook for synchronous APIs (compiles away completely).
pub(crate) struct NeverCancel;

impl CancelCheck for NeverCancel {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn is_cancelled(&self) -> bool {
        false
    }
}

/// Batched sequential/parallel block dispatch with cooperative cancellation shared by all 11 formats.
///
/// - Runs sequentially when `block_count < 256` or `jobs == 1` (or `parallel` feature disabled),
///   checking `cancel.is_cancelled()` once per block row `by`.
/// - Inherits the active Rayon pool when `jobs == 0`, checking `cancel.is_cancelled()` once per
///   `BLOCKS_PER_TASK` (16-block) batch via `try_fold`/`try_reduce`.
fn dispatch_blocks_cancellable<F, C>(
    dims: Dimensions,
    bpb: usize,
    jobs: usize,
    out: &mut [u8],
    cancel: &C,
    encode_one: F,
) -> Result<EncodeStats, EncodeError>
where
    F: Fn(u32, u32, &mut [u8], &mut EncodeStats) + Sync,
    C: CancelCheck,
{
    let run_sequential = |dst_buf: &mut [u8]| -> Result<EncodeStats, EncodeError> {
        let bw = dims.blocks_x() as usize;
        let bh = dims.blocks_y() as usize;
        let mut stats = EncodeStats::default();
        for by in 0..bh {
            if cancel.is_cancelled() {
                return Err(EncodeError::TaskCancelled);
            }
            let row_start = by * bw * bpb;
            for bx in 0..bw {
                let off = row_start + bx * bpb;
                encode_one(
                    bx as u32,
                    by as u32,
                    &mut dst_buf[off..off + bpb],
                    &mut stats,
                );
            }
        }
        if cancel.is_cancelled() {
            return Err(EncodeError::TaskCancelled);
        }
        Ok(stats)
    };

    #[cfg(feature = "parallel")]
    {
        let block_count = dims.block_count();
        if jobs == 1 || block_count < PARALLEL_MIN_BLOCKS {
            return run_sequential(out);
        }

        let run_parallel = |dst_buf: &mut [u8]| -> Result<EncodeStats, EncodeError> {
            let bw = dims.blocks_x() as usize;
            let chunk_bytes = bpb * BLOCKS_PER_TASK;
            let result = dst_buf
                .par_chunks_mut(chunk_bytes)
                .enumerate()
                .try_fold(EncodeStats::default, |mut stats, (task_idx, task_buf)| {
                    if cancel.is_cancelled() {
                        return Err(EncodeError::TaskCancelled);
                    }
                    let base_block = task_idx * BLOCKS_PER_TASK;
                    for (local_idx, dst) in task_buf.chunks_exact_mut(bpb).enumerate() {
                        let idx = base_block + local_idx;
                        let bx = (idx % bw) as u32;
                        let by = (idx / bw) as u32;
                        encode_one(bx, by, dst, &mut stats);
                    }
                    Ok(stats)
                })
                .try_reduce(EncodeStats::default, |a, b| Ok(a.merge(b)))?;
            if cancel.is_cancelled() {
                return Err(EncodeError::TaskCancelled);
            }
            Ok(result)
        };

        if jobs == 0 {
            run_parallel(out)
        } else {
            let threads = jobs.min((block_count / 32).max(1));
            if threads <= 1 {
                run_sequential(out)
            } else {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|e| EncodeError::ThreadPoolBuild(e.to_string()))?;
                pool.install(|| run_parallel(out))
            }
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        let _ = jobs;
        run_sequential(out)
    }
}

/// Encodes one 4x4 RGBA8 block in any of the 11 [`TextureFormat`]s into `dst` (8 or 16 bytes).
#[inline]
fn encode_rgba_block_for_format(
    block: &Block4x4,
    format: TextureFormat,
    options: &EncodeOptions,
    dst: &mut [u8],
    stats: &mut EncodeStats,
) {
    let effort = options.effort.value();
    match format {
        TextureFormat::Rgba8 | TextureFormat::Srgba8 => {
            let (eac_bytes, const_alpha) = eac::encode_eac_alpha(&block.a, effort);
            let weights = BlockWeights::from_block_for_format(block, options.metric, format);
            let (rgb_bytes, mode, solid_rgb) =
                etc2_rgb::encode_rgb_for_format(block, &weights, format, options.metric, effort);
            dst[0..8].copy_from_slice(&eac_bytes);
            dst[8..16].copy_from_slice(&rgb_bytes);
            stats.record(mode, solid_rgb, const_alpha);
        }
        TextureFormat::Etc1
        | TextureFormat::Rgb8
        | TextureFormat::Srgb8
        | TextureFormat::Rgb8A1
        | TextureFormat::Srgb8A1 => {
            let weights = BlockWeights::from_block_for_format(block, options.metric, format);
            let (rgb_bytes, mode, solid_rgb) =
                etc2_rgb::encode_rgb_for_format(block, &weights, format, options.metric, effort);
            dst[0..8].copy_from_slice(&rgb_bytes);
            stats.record(mode, solid_rgb, false);
        }
        TextureFormat::R11 | TextureFormat::SignedR11 => {
            let signed = format.is_signed();
            let mut vals = [0i32; 16];
            for p in 0..16 {
                vals[p] = if signed {
                    decode::u8_to_i11(block.r[p])
                } else {
                    decode::u8_to_u11(block.r[p])
                };
            }
            let (bytes, was_const) = eac::encode_eac_r11(&vals, None, signed, effort);
            dst[0..8].copy_from_slice(&bytes);
            stats.record_r11(was_const);
        }
        TextureFormat::Rg11 | TextureFormat::SignedRg11 => {
            let signed = format.is_signed();
            let mut vals_r = [0i32; 16];
            let mut vals_g = [0i32; 16];
            for p in 0..16 {
                if signed {
                    vals_r[p] = decode::u8_to_i11(block.r[p]);
                    vals_g[p] = decode::u8_to_i11(block.g[p]);
                } else {
                    vals_r[p] = decode::u8_to_u11(block.r[p]);
                    vals_g[p] = decode::u8_to_u11(block.g[p]);
                }
            }
            let (bytes_r, bytes_g, both_const) = if matches!(options.metric, ErrorMetric::NormalXyz)
            {
                const SCALE: f32 = 2.0 / 255.0;
                let mut nx = [0.0f32; 16];
                let mut ny = [0.0f32; 16];
                for p in 0..16 {
                    nx[p] = (f32::from(block.r[p])).mul_add(SCALE, -1.0);
                    ny[p] = (f32::from(block.g[p])).mul_add(SCALE, -1.0);
                }
                eac::encode_rg11_normalxyz(&nx, &ny, &vals_r, &vals_g, signed, effort)
            } else {
                let (br, cr) = eac::encode_eac_r11(&vals_r, None, signed, effort);
                let (bg, cg) = eac::encode_eac_r11(&vals_g, None, signed, effort);
                (br, bg, cr && cg)
            };
            dst[0..8].copy_from_slice(&bytes_r);
            dst[8..16].copy_from_slice(&bytes_g);
            stats.record_r11(both_const);
        }
    }
}

pub(crate) fn encode_format_into_cancellable<C: CancelCheck>(
    rgba: &[u8],
    dims: Dimensions,
    format: TextureFormat,
    options: &EncodeOptions,
    out: &mut [u8],
    cancel: &C,
) -> Result<EncodeStats, EncodeError> {
    if rgba.len() != dims.rgba_byte_len() {
        return Err(EncodeError::InputSizeMismatch {
            expected: dims.rgba_byte_len(),
            actual: rgba.len(),
        });
    }
    let expected_out = dims.encoded_byte_len_for(format);
    if out.len() != expected_out {
        return Err(EncodeError::OutputSizeMismatch {
            expected: expected_out,
            actual: out.len(),
        });
    }

    let bpb = format.block_byte_len();
    dispatch_blocks_cancellable(
        dims,
        bpb,
        options.jobs,
        out,
        cancel,
        |bx, by, dst, stats| {
            let block = Block4x4::extract(rgba, dims, bx, by);
            encode_rgba_block_for_format(&block, format, options, dst, stats);
        },
    )
}

/// Encodes a tightly packed RGBA8 image into a caller-provided compressed block buffer in any of
/// the 11 OpenGL ES 3.0 [`TextureFormat`]s.
///
/// Output bytes and [`EncodeStats`] are 100% deterministic regardless of `options.jobs`.
///
/// # Errors
/// Returns [`EncodeError::InputSizeMismatch`], [`EncodeError::OutputSizeMismatch`], or
/// [`EncodeError::ThreadPoolBuild`].
pub fn encode_format_into(
    rgba: &[u8],
    dims: Dimensions,
    format: TextureFormat,
    options: &EncodeOptions,
    out: &mut [u8],
) -> Result<EncodeStats, EncodeError> {
    encode_format_into_cancellable(rgba, dims, format, options, out, &NeverCancel)
}

/// Encodes a tightly packed RGBA8 image into a newly allocated compressed byte vector in any of
/// the 11 OpenGL ES 3.0 [`TextureFormat`]s.
///
/// Validates `rgba.len() == dims.rgba_byte_len()` before allocating the output buffer.
///
/// # Errors
/// Returns [`EncodeError::InputSizeMismatch`] or [`EncodeError::ThreadPoolBuild`].
pub fn encode_format(
    rgba: &[u8],
    dims: Dimensions,
    format: TextureFormat,
    options: &EncodeOptions,
) -> Result<(Vec<u8>, EncodeStats), EncodeError> {
    if rgba.len() != dims.rgba_byte_len() {
        return Err(EncodeError::InputSizeMismatch {
            expected: dims.rgba_byte_len(),
            actual: rgba.len(),
        });
    }
    let mut out = vec![0u8; dims.encoded_byte_len_for(format)];
    let stats = encode_format_into(rgba, dims, format, options, &mut out)?;
    Ok((out, stats))
}

/// Encodes a tightly packed RGBA8 image into a caller-provided `ETC2_RGBA8_EAC` output buffer.
///
/// Output bytes are 100% deterministic regardless of `options.jobs`.
///
/// # Errors
/// Returns [`EncodeError::InputSizeMismatch`], [`EncodeError::OutputSizeMismatch`], or
/// [`EncodeError::ThreadPoolBuild`].
pub fn encode_rgba8_into(
    rgba: &[u8],
    dims: Dimensions,
    options: &EncodeOptions,
    out: &mut [u8],
) -> Result<EncodeStats, EncodeError> {
    encode_format_into(rgba, dims, TextureFormat::Rgba8, options, out)
}

/// Encodes a tightly packed RGBA8 image into a newly allocated `ETC2_RGBA8_EAC` byte vector.
///
/// Validates `rgba.len() == dims.rgba_byte_len()` before allocating the output buffer.
///
/// # Errors
/// Returns [`EncodeError::InputSizeMismatch`] or [`EncodeError::ThreadPoolBuild`].
pub fn encode_rgba8(
    rgba: &[u8],
    dims: Dimensions,
    options: &EncodeOptions,
) -> Result<(Vec<u8>, EncodeStats), EncodeError> {
    encode_format(rgba, dims, TextureFormat::Rgba8, options)
}

/// Extracts a 4x4 column-major scalar `f32` block with edge clamping.
#[inline]
fn extract_r11_block_f32(samples: &[f32], dims: Dimensions, bx: u32, by: u32) -> [f32; 16] {
    let w = dims.width() as usize;
    let h = dims.height() as usize;
    let x0 = (bx as usize) * 4;
    let y0 = (by as usize) * 4;
    let mut out = [0.0f32; 16];

    if x0 + 4 <= w && y0 + 4 <= h {
        for y in 0..4 {
            let row_off = (y0 + y) * w + x0;
            for x in 0..4 {
                out[x * 4 + y] = samples[row_off + x];
            }
        }
    } else {
        let max_x = w - 1;
        let max_y = h - 1;
        for y in 0..4 {
            let sy = (y0 + y).min(max_y);
            let row_off = sy * w;
            for x in 0..4 {
                let sx = (x0 + x).min(max_x);
                out[x * 4 + y] = samples[row_off + sx];
            }
        }
    }
    out
}

/// Extracts a 4x4 column-major interleaved 2-channel `f32` block with edge clamping.
#[inline]
fn extract_rg11_block_f32(
    samples: &[f32],
    dims: Dimensions,
    bx: u32,
    by: u32,
) -> ([f32; 16], [f32; 16]) {
    let w = dims.width() as usize;
    let h = dims.height() as usize;
    let stride = w * 2;
    let x0 = (bx as usize) * 4;
    let y0 = (by as usize) * 4;
    let mut r = [0.0f32; 16];
    let mut g = [0.0f32; 16];

    if x0 + 4 <= w && y0 + 4 <= h {
        for y in 0..4 {
            let row_off = (y0 + y) * stride + x0 * 2;
            for x in 0..4 {
                let p = x * 4 + y;
                r[p] = samples[row_off + x * 2];
                g[p] = samples[row_off + x * 2 + 1];
            }
        }
    } else {
        let max_x = w - 1;
        let max_y = h - 1;
        for y in 0..4 {
            let sy = (y0 + y).min(max_y);
            let row_off = sy * stride;
            for x in 0..4 {
                let sx = (x0 + x).min(max_x);
                let off = row_off + sx * 2;
                let p = x * 4 + y;
                r[p] = samples[off];
                g[p] = samples[off + 1];
            }
        }
    }
    (r, g)
}

pub(crate) fn encode_r11_f32_into_cancellable<C: CancelCheck>(
    samples: &[f32],
    dims: Dimensions,
    format: TextureFormat,
    options: &EncodeOptions,
    out: &mut [u8],
    cancel: &C,
) -> Result<EncodeStats, EncodeError> {
    let signed = match format {
        TextureFormat::R11 => false,
        TextureFormat::SignedR11 => true,
        _ => {
            return Err(EncodeError::UnsupportedFormat {
                format: format.canonical_name().to_owned(),
            });
        }
    };
    let expected_in = dims.r11_sample_len();
    if samples.len() != expected_in {
        return Err(EncodeError::InputSizeMismatch {
            expected: expected_in,
            actual: samples.len(),
        });
    }
    let expected_out = dims.encoded_byte_len_for(format);
    if out.len() != expected_out {
        return Err(EncodeError::OutputSizeMismatch {
            expected: expected_out,
            actual: out.len(),
        });
    }

    let effort = options.effort.value();
    dispatch_blocks_cancellable(dims, 8, options.jobs, out, cancel, |bx, by, dst, stats| {
        let block = extract_r11_block_f32(samples, dims, bx, by);
        let mut vals = [0i32; 16];
        for p in 0..16 {
            vals[p] = if signed {
                decode::f32_to_i11(block[p])
            } else {
                decode::f32_to_u11(block[p])
            };
        }
        let (bytes, was_const) = eac::encode_eac_r11(&vals, None, signed, effort);
        dst.copy_from_slice(&bytes);
        stats.record_r11(was_const);
    })
}

/// Encodes normalized `f32` single-channel samples (`[0.0, 1.0]` for `R11`, `[-1.0, 1.0]` for
/// `SignedR11`) into a caller-provided 8-byte/block EAC buffer.
///
/// Non-finite inputs (`NaN`, `±inf`) are clamped safely without panicking.
///
/// # Errors
/// Returns [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`],
/// [`EncodeError::OutputSizeMismatch`], or [`EncodeError::ThreadPoolBuild`].
pub fn encode_r11_f32_into(
    samples: &[f32],
    dims: Dimensions,
    format: TextureFormat,
    options: &EncodeOptions,
    out: &mut [u8],
) -> Result<EncodeStats, EncodeError> {
    encode_r11_f32_into_cancellable(samples, dims, format, options, out, &NeverCancel)
}

/// Encodes normalized `f32` single-channel samples into a newly allocated `R11` / `SIGNED_R11`
/// byte vector.
///
/// # Errors
/// Returns [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`], or
/// [`EncodeError::ThreadPoolBuild`].
pub fn encode_r11_f32(
    samples: &[f32],
    dims: Dimensions,
    format: TextureFormat,
    options: &EncodeOptions,
) -> Result<(Vec<u8>, EncodeStats), EncodeError> {
    if !matches!(format, TextureFormat::R11 | TextureFormat::SignedR11) {
        return Err(EncodeError::UnsupportedFormat {
            format: format.canonical_name().to_owned(),
        });
    }
    if samples.len() != dims.r11_sample_len() {
        return Err(EncodeError::InputSizeMismatch {
            expected: dims.r11_sample_len(),
            actual: samples.len(),
        });
    }
    let mut out = vec![0u8; dims.encoded_byte_len_for(format)];
    let stats = encode_r11_f32_into(samples, dims, format, options, &mut out)?;
    Ok((out, stats))
}

pub(crate) fn encode_rg11_f32_into_cancellable<C: CancelCheck>(
    samples: &[f32],
    dims: Dimensions,
    format: TextureFormat,
    options: &EncodeOptions,
    out: &mut [u8],
    cancel: &C,
) -> Result<EncodeStats, EncodeError> {
    let signed = match format {
        TextureFormat::Rg11 => false,
        TextureFormat::SignedRg11 => true,
        _ => {
            return Err(EncodeError::UnsupportedFormat {
                format: format.canonical_name().to_owned(),
            });
        }
    };
    let expected_in = dims.rg11_sample_len();
    if samples.len() != expected_in {
        return Err(EncodeError::InputSizeMismatch {
            expected: expected_in,
            actual: samples.len(),
        });
    }
    let expected_out = dims.encoded_byte_len_for(format);
    if out.len() != expected_out {
        return Err(EncodeError::OutputSizeMismatch {
            expected: expected_out,
            actual: out.len(),
        });
    }

    let effort = options.effort.value();
    let use_normal_weights = matches!(options.metric, ErrorMetric::NormalXyz);
    dispatch_blocks_cancellable(dims, 16, options.jobs, out, cancel, |bx, by, dst, stats| {
        let (rf, gf) = extract_rg11_block_f32(samples, dims, bx, by);
        let mut vals_r = [0i32; 16];
        let mut vals_g = [0i32; 16];
        for p in 0..16 {
            if signed {
                vals_r[p] = decode::f32_to_i11(rf[p]);
                vals_g[p] = decode::f32_to_i11(gf[p]);
            } else {
                vals_r[p] = decode::f32_to_u11(rf[p]);
                vals_g[p] = decode::f32_to_u11(gf[p]);
            }
        }

        let (bytes_r, bytes_g, both_const) = if use_normal_weights {
            let (nx, ny) = if signed {
                (rf, gf)
            } else {
                let mut ux = [0.0f32; 16];
                let mut uy = [0.0f32; 16];
                for p in 0..16 {
                    ux[p] = rf[p].mul_add(2.0, -1.0);
                    uy[p] = gf[p].mul_add(2.0, -1.0);
                }
                (ux, uy)
            };
            eac::encode_rg11_normalxyz(&nx, &ny, &vals_r, &vals_g, signed, effort)
        } else {
            let (br, cr) = eac::encode_eac_r11(&vals_r, None, signed, effort);
            let (bg, cg) = eac::encode_eac_r11(&vals_g, None, signed, effort);
            (br, bg, cr && cg)
        };

        dst[0..8].copy_from_slice(&bytes_r);
        dst[8..16].copy_from_slice(&bytes_g);
        stats.record_r11(both_const);
    })
}

/// Encodes interleaved normalized `f32` two-channel samples (`width * height * 2`,
/// `[0.0, 1.0]` for `Rg11`, `[-1.0, 1.0]` for `SignedRg11`) into a caller-provided 16-byte/block
/// EAC buffer.
///
/// When `options.metric == ErrorMetric::NormalXyz`, applies per-pixel tangent-space Jacobian
/// weights (`1 + nx^2 / nz^2` and `1 + ny^2 / nz^2`) to minimize reconstructed 3D normal angular
/// distortion.
///
/// # Errors
/// Returns [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`],
/// [`EncodeError::OutputSizeMismatch`], or [`EncodeError::ThreadPoolBuild`].
pub fn encode_rg11_f32_into(
    samples: &[f32],
    dims: Dimensions,
    format: TextureFormat,
    options: &EncodeOptions,
    out: &mut [u8],
) -> Result<EncodeStats, EncodeError> {
    encode_rg11_f32_into_cancellable(samples, dims, format, options, out, &NeverCancel)
}

/// Encodes interleaved normalized `f32` two-channel samples into a newly allocated
/// `RG11` / `SIGNED_RG11` byte vector.
///
/// # Errors
/// Returns [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`], or
/// [`EncodeError::ThreadPoolBuild`].
pub fn encode_rg11_f32(
    samples: &[f32],
    dims: Dimensions,
    format: TextureFormat,
    options: &EncodeOptions,
) -> Result<(Vec<u8>, EncodeStats), EncodeError> {
    if !matches!(format, TextureFormat::Rg11 | TextureFormat::SignedRg11) {
        return Err(EncodeError::UnsupportedFormat {
            format: format.canonical_name().to_owned(),
        });
    }
    if samples.len() != dims.rg11_sample_len() {
        return Err(EncodeError::InputSizeMismatch {
            expected: dims.rg11_sample_len(),
            actual: samples.len(),
        });
    }
    let mut out = vec![0u8; dims.encoded_byte_len_for(format)];
    let stats = encode_rg11_f32_into(samples, dims, format, options, &mut out)?;
    Ok((out, stats))
}

#[cfg(test)]
mod internal_spec_tests {
    use super::*;
    use crate::etc2_rgb::{
        classify_rgb_mode, classify_rgb_mode_for_format, pack_differential, pack_h_mode,
        pack_h_mode_punchthrough, pack_individual, pack_planar, pack_t_mode,
        pack_t_mode_with_opaque, project_differential_channel,
    };
    use crate::format::{SRGB_TO_LIN14, SRGB_TO_LINEAR_F32};

    #[test]
    fn planar_trigger_covers_all_16_b_cases() {
        for ro in [0u8, 1, 3, 4, 31, 32, 62, 63] {
            for go in [0u8, 1, 63, 64, 65, 126, 127] {
                for bo in 0u8..=63 {
                    let bytes = pack_planar([ro, go, bo], [17, 73, 41], [52, 19, 9]);
                    assert_eq!(
                        classify_rgb_mode(bytes),
                        RgbMode::Planar,
                        "Planar misclassified for ro={ro}, go={go}, bo={bo}"
                    );
                }
            }
        }
    }

    #[test]
    fn t_mode_trigger_covers_all_16_r1_cases_both_opaque_flags() {
        for r1 in 0u8..=15 {
            let bytes_op = pack_t_mode([r1, 5, 10], [12, 3, 7], 4, 0x1234_5678);
            assert_eq!(
                classify_rgb_mode(bytes_op),
                RgbMode::T,
                "T-mode misclassified for r1={r1}"
            );
            let bytes_pt = pack_t_mode_with_opaque([r1, 5, 10], [12, 3, 7], 4, 0x1234_5678, false);
            assert_eq!(
                classify_rgb_mode_for_format(bytes_pt, TextureFormat::Rgb8A1),
                RgbMode::T,
                "T-mode punchthrough misclassified for r1={r1}"
            );
        }
    }

    #[test]
    fn h_mode_trigger_covers_all_16_g1_b1_cases_and_da_parity() {
        for r1 in 0u8..=15 {
            for g1 in [0u8, 1, 2, 7, 8, 9, 14, 15] {
                for b1 in 0u8..=15 {
                    for da in 0u8..8 {
                        let c1 = [r1, g1, b1];
                        let c2 = [r1 ^ 1, g1, b1];
                        let bytes = pack_h_mode(c1, c2, da, 0xAAAA_5555);
                        assert!(bytes.is_some());
                        if let Some(b) = bytes {
                            assert_eq!(
                                classify_rgb_mode(b),
                                RgbMode::H,
                                "H-mode misclassified for c1={c1:?}, da={da}"
                            );
                        }
                    }
                }
            }
        }
        for da in 0u8..8 {
            let res = pack_h_mode([5, 5, 5], [5, 5, 5], da, 0);
            if da % 2 == 0 {
                assert!(res.is_none());
            } else {
                assert!(res.is_some());
                if let Some(b) = res {
                    assert_eq!(classify_rgb_mode(b), RgbMode::H);
                }
            }
        }
    }

    #[test]
    fn h_mode_punchthrough_never_swaps_and_enforces_da_parity() {
        let lo = 0xFFFF_0000; // all ci = 2 (transparent)
        // c1 < c2 => key1 < key2 => valid da MUST be even; odd da MUST return None.
        let c1 = [2, 3, 4];
        let c2 = [12, 13, 14];
        for da in 0u8..8 {
            let res = pack_h_mode_punchthrough(c1, c2, da, lo);
            if da % 2 == 0 {
                assert!(res.is_some());
                if let Some(b) = res {
                    assert_eq!(
                        classify_rgb_mode_for_format(b, TextureFormat::Rgb8A1),
                        RgbMode::H
                    );
                    // Verify opaque bit is 0 and lo was NOT flipped!
                    assert_eq!((b[3] >> 1) & 1, 0);
                    assert_eq!([b[4], b[5], b[6], b[7]], lo.to_be_bytes());
                }
            } else {
                assert!(res.is_none());
            }
        }
        // c1 >= c2 => valid da MUST be odd; even da MUST return None.
        for da in 0u8..8 {
            let res = pack_h_mode_punchthrough(c2, c1, da, lo);
            if da % 2 == 1 {
                assert!(res.is_some());
                if let Some(b) = res {
                    assert_eq!(
                        classify_rgb_mode_for_format(b, TextureFormat::Rgb8A1),
                        RgbMode::H
                    );
                    assert_eq!((b[3] >> 1) & 1, 0);
                    assert_eq!([b[4], b[5], b[6], b[7]], lo.to_be_bytes());
                }
            } else {
                assert!(res.is_none());
            }
        }
    }

    #[test]
    fn differential_bounds_check_rejects_overflows() {
        assert!(pack_differential(false, [0, 10, 10], [-1, 0, 0], 0, 0, 0).is_none());
        assert!(pack_differential(false, [31, 10, 10], [1, 0, 0], 0, 0, 0).is_none());
        assert!(pack_differential(false, [10, 10, 10], [4, 0, 0], 0, 0, 0).is_none());
        assert!(pack_differential(false, [10, 10, 10], [-5, 0, 0], 0, 0, 0).is_none());
        let ok = pack_differential(true, [0, 31, 15], [0, -1, 3], 2, 5, 0);
        assert!(ok.is_some());
        if let Some(b) = ok {
            assert_eq!(classify_rgb_mode(b), RgbMode::Differential);
        }
        let ind = pack_individual(false, [1, 2, 3], [4, 5, 6], 0, 1, 0);
        assert_eq!(classify_rgb_mode(ind), RgbMode::Individual);
    }

    #[test]
    fn project_differential_channel_clamps_extreme_modifier_refit_targets() {
        for &(t0, w0, t1, w1) in &[
            (0.0, 255, 438.0, 255),
            (438.0, 255, 0.0, 255),
            (-183.0, 255, 438.0, 255),
            (438.0, 255, -183.0, 255),
            (438.0, 1, 438.0, 255),
            (-183.0, 255, -183.0, 1),
            (10.0, 1, 438.0, 2000),
            (438.0, 2000, 10.0, 1),
        ] {
            let (v1, dv) = project_differential_channel(t0, w0, t1, w1);
            assert!(v1 <= 31, "v1={v1} out of 0..=31 for ({t0}, {t1})");
            assert!((-4..=3).contains(&dv), "dv={dv} out of -4..=3");
            let v2 = i32::from(v1) + i32::from(dv);
            assert!(
                (0..=31).contains(&v2),
                "v1+dv={v2} out of 0..=31 for ({t0}, {t1})"
            );
        }
    }

    #[test]
    fn srgb_luts_match_exact_iec_61966_2_1_formula() {
        for v in 0..256usize {
            let c = (v as f64) / 255.0;
            let exact = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
            let expected_f32 = exact as f32;
            let actual_f32 = SRGB_TO_LINEAR_F32[v];
            assert!(
                (actual_f32 - expected_f32).abs() <= 1e-7,
                "SRGB_TO_LINEAR_F32[{v}] mismatch: got {actual_f32}, expected {expected_f32}"
            );
            let expected_lin14 = (exact * 16383.0).round() as i32;
            assert_eq!(
                SRGB_TO_LIN14[v], expected_lin14,
                "SRGB_TO_LIN14[{v}] mismatch"
            );
        }
    }

    #[test]
    fn pixel_error_is_overflow_and_oob_safe() {
        let mut weights = BlockWeights {
            wr: u32::MAX,
            wg: u32::MAX,
            wb: u32::MAX,
            sum_w: 16 * 255,
            w: [255; 16],
            uniform: true,
            all_zero_alpha: false,
        };
        assert_eq!(
            weights.pixel_error(0, i32::MIN, i32::MAX, i32::MIN),
            u64::MAX
        );
        assert_eq!(weights.pixel_error(16, 1, 2, 3), 0);
        assert_eq!(weights.pixel_error(usize::MAX, i32::MIN, i32::MAX, 0), 0);

        // Verify exact result on normal weights and 8-bit deltas.
        weights.wr = 2126;
        weights.wg = 7152;
        weights.wb = 722;
        assert_eq!(
            weights.pixel_error(3, -10, 20, -30),
            255u64 * (2126 * 100 + 7152 * 400 + 722 * 900)
        );
    }
}
