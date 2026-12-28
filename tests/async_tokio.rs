//! Comprehensive acceptance tests for the opt-in Tokio async bridge (`async-tokio` feature).

#![cfg(feature = "async-tokio")]

use std::error::Error;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use etc2_rs::{
    AsyncEncoder, Dimensions, Effort, EncodeError, EncodeOptions, ErrorMetric, TextureFormat,
    decode_format_rgba8, decode_format_rgba8_async, decode_r11_f32, decode_r11_f32_async,
    decode_rg11_f32, decode_rg11_f32_async, decode_rgba8, decode_rgba8_async, encode_format,
    encode_format_async, encode_r11_f32, encode_r11_f32_async, encode_rg11_f32,
    encode_rg11_f32_async, encode_rgba8, encode_rgba8_async,
};
use tokio::task::JoinSet;

#[cfg(feature = "parallel")]
use etc2_rs::MAX_POOL_THREADS;

type TestResult = Result<(), Box<dyn Error>>;

fn make_rich_rgba(w: u32, h: u32, seed: u32) -> Vec<u8> {
    let mut out = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let o = ((y * w + x) * 4) as usize;
            let v = x
                .wrapping_mul(37)
                .wrapping_add(y.wrapping_mul(17))
                .wrapping_add(seed.wrapping_mul(53));
            out[o] = ((v ^ (x * 7)) & 255) as u8;
            out[o + 1] = ((v.wrapping_add(y * 13)) & 255) as u8;
            out[o + 2] = (255u32.wrapping_sub((x + y + seed) * 3) & 255) as u8;
            out[o + 3] = if (x + y + seed).is_multiple_of(7) {
                0
            } else if (x ^ y).is_multiple_of(5) {
                128
            } else {
                255
            };
        }
    }
    out
}

/// 1. `current_thread` reactor responsiveness: a 2 ms interval timer must keep ticking
///    while a heavy `256x256` `Effort::HIGH` encode + decode executes off-reactor.
#[tokio::test(flavor = "current_thread")]
async fn current_thread_reactor_stays_responsive_during_encode_and_decode() -> TestResult {
    let dims = Dimensions::new(256, 256)?;
    let rgba = make_rich_rgba(256, 256, 7);

    let ticks = Arc::new(AtomicUsize::new(0));
    let ticks_bg = Arc::clone(&ticks);
    let ticker = tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(2));
        loop {
            interval.tick().await;
            ticks_bg.fetch_add(1, Ordering::Relaxed);
        }
    });

    // Yield once so ticker arms before encode starts.
    tokio::task::yield_now().await;

    let opts = EncodeOptions::default().with_effort(Effort::HIGH);
    let (blocks, stats) = encode_rgba8_async(rgba.clone(), dims, opts).await?;
    assert_eq!(stats.blocks_total, dims.block_count());

    let decoded = decode_rgba8_async(blocks, dims).await?;
    assert_eq!(decoded.len(), dims.rgba_byte_len());

    ticker.abort();
    let observed = ticks.load(Ordering::Relaxed);
    assert!(
        observed >= 3,
        "expected current_thread interval ticker to fire >= 3 times during heavy encode+decode, got {observed}"
    );
    Ok(())
}

/// 2. All 11 formats and all 8 async APIs match synchronous outputs bit-for-bit on `67x53`
///    (non-multiple-of-4), including `ErrorMetric::NormalXyz`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn all_11_formats_and_all_8_apis_match_sync_bit_for_bit() -> TestResult {
    let dims = Dimensions::new(67, 53)?;
    let rgba = make_rich_rgba(67, 53, 19);
    let opts = EncodeOptions::default().with_effort(Effort::FAST);
    let enc = AsyncEncoder::global();

    for fmt in TextureFormat::ALL {
        let (sync_blocks, sync_stats) = encode_format(&rgba, dims, fmt, &opts)?;
        let (async_blocks, async_stats) =
            encode_format_async(rgba.clone(), dims, fmt, opts).await?;
        assert_eq!(async_blocks, sync_blocks, "{fmt}: async encode mismatch");
        assert_eq!(async_stats, sync_stats, "{fmt}: async stats mismatch");

        let sync_dec = decode_format_rgba8(&sync_blocks, dims, fmt)?;
        let async_dec = decode_format_rgba8_async(async_blocks.clone(), dims, fmt).await?;
        assert_eq!(async_dec, sync_dec, "{fmt}: async decode mismatch");

        let (m_blocks, m_stats) = enc.encode_format(rgba.clone(), dims, fmt, opts).await?;
        assert_eq!(m_blocks, sync_blocks);
        assert_eq!(m_stats, sync_stats);
        let m_dec = enc.decode_format_rgba8(m_blocks, dims, fmt).await?;
        assert_eq!(m_dec, sync_dec);
    }

    // RGBA8 dedicated helpers
    let (sync_rgba_blk, sync_rgba_st) = encode_rgba8(&rgba, dims, &opts)?;
    let (async_rgba_blk, async_rgba_st) = encode_rgba8_async(rgba.clone(), dims, opts).await?;
    assert_eq!(async_rgba_blk, sync_rgba_blk);
    assert_eq!(async_rgba_st, sync_rgba_st);
    assert_eq!(
        decode_rgba8_async(async_rgba_blk, dims).await?,
        decode_rgba8(&sync_rgba_blk, dims)?
    );

    // NormalXyz on RGB8, RG11, and SIGNED_RG11
    let normal_opts = EncodeOptions::default()
        .with_effort(Effort::FAST)
        .with_metric(ErrorMetric::NormalXyz);
    for fmt in [
        TextureFormat::Rgb8,
        TextureFormat::Rg11,
        TextureFormat::SignedRg11,
    ] {
        let (sb, ss) = encode_format(&rgba, dims, fmt, &normal_opts)?;
        let (ab, as_) = encode_format_async(rgba.clone(), dims, fmt, normal_opts).await?;
        assert_eq!(ab, sb, "NormalXyz {fmt}: bytes mismatch");
        assert_eq!(as_, ss, "NormalXyz {fmt}: stats mismatch");
    }

    // R11 / SIGNED_R11 f32 APIs
    let r11_u: Vec<f32> = (0..dims.r11_sample_len())
        .map(|i| ((i * 29) % 1000) as f32 / 999.0)
        .collect();
    for fmt in [TextureFormat::R11, TextureFormat::SignedR11] {
        let samples: Vec<f32> = if fmt.is_signed() {
            r11_u.iter().map(|&v| v * 2.0 - 1.0).collect()
        } else {
            r11_u.clone()
        };
        let (sb, ss) = encode_r11_f32(&samples, dims, fmt, &opts)?;
        let (ab, as_) = encode_r11_f32_async(samples.clone(), dims, fmt, opts).await?;
        assert_eq!(ab, sb);
        assert_eq!(as_, ss);
        assert_eq!(
            decode_r11_f32_async(ab.clone(), dims, fmt).await?,
            decode_r11_f32(&sb, dims, fmt)?
        );

        let (mb, ms) = enc.encode_r11_f32(samples, dims, fmt, opts).await?;
        assert_eq!(mb, sb);
        assert_eq!(ms, ss);
        assert_eq!(
            enc.decode_r11_f32(mb, dims, fmt).await?,
            decode_r11_f32(&sb, dims, fmt)?
        );
    }

    // RG11 / SIGNED_RG11 f32 APIs (including NormalXyz)
    let rg11_u: Vec<f32> = (0..dims.rg11_sample_len())
        .map(|i| ((i * 41) % 1000) as f32 / 999.0)
        .collect();
    for fmt in [TextureFormat::Rg11, TextureFormat::SignedRg11] {
        let samples: Vec<f32> = if fmt.is_signed() {
            rg11_u.iter().map(|&v| v * 2.0 - 1.0).collect()
        } else {
            rg11_u.clone()
        };
        let (sb, ss) = encode_rg11_f32(&samples, dims, fmt, &normal_opts)?;
        let (ab, as_) = encode_rg11_f32_async(samples.clone(), dims, fmt, normal_opts).await?;
        assert_eq!(ab, sb);
        assert_eq!(as_, ss);
        assert_eq!(
            decode_rg11_f32_async(ab.clone(), dims, fmt).await?,
            decode_rg11_f32(&sb, dims, fmt)?
        );

        let (mb, ms) = enc.encode_rg11_f32(samples, dims, fmt, normal_opts).await?;
        assert_eq!(mb, sb);
        assert_eq!(ms, ss);
        assert_eq!(
            enc.decode_rg11_f32(mb, dims, fmt).await?,
            decode_rg11_f32(&sb, dims, fmt)?
        );
    }

    Ok(())
}

/// 3. Zero-copy buffer types (`Vec<u8>`, `Arc<[u8]>`, `Box<[u8]>`, `Arc<[f32]>`) and `'static`
///    `tokio::spawn` / `JoinSet` independence (encoder dropped before awaiting).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn zero_copy_buffers_and_static_spawn_joinset() -> TestResult {
    let dims = Dimensions::new(32, 24)?;
    let raw_vec = make_rich_rgba(32, 24, 3);
    let raw_arc: Arc<[u8]> = Arc::from(raw_vec.as_slice());
    let raw_box: Box<[u8]> = raw_vec.clone().into_boxed_slice();
    let f32_arc: Arc<[f32]> = Arc::from(
        (0..dims.r11_sample_len())
            .map(|i| (i % 256) as f32 / 255.0)
            .collect::<Vec<_>>(),
    );

    let opts = EncodeOptions::default().with_effort(Effort::FAST);
    let (expected_rgba, _) = encode_rgba8(&raw_vec, dims, &opts)?;
    let (expected_r11, _) = encode_r11_f32(&f32_arc, dims, TextureFormat::R11, &opts)?;

    let (h_vec, h_arc1, h_arc2, h_box, mut set) = {
        let local_enc = AsyncEncoder::global();
        let h_vec = tokio::spawn(local_enc.encode_rgba8(raw_vec, dims, opts));
        let h_arc1 = tokio::spawn(local_enc.encode_rgba8(Arc::clone(&raw_arc), dims, opts));
        let h_arc2 = tokio::spawn(local_enc.encode_rgba8(Arc::clone(&raw_arc), dims, opts));
        let h_box = tokio::spawn(local_enc.encode_rgba8(raw_box, dims, opts));

        let mut set = JoinSet::new();
        set.spawn(local_enc.encode_r11_f32(Arc::clone(&f32_arc), dims, TextureFormat::R11, opts));
        set.spawn(local_enc.encode_r11_f32(Arc::clone(&f32_arc), dims, TextureFormat::R11, opts));
        // `local_enc` goes out of scope here, proving returned futures are `'static`.
        (h_vec, h_arc1, h_arc2, h_box, set)
    };

    assert_eq!(h_vec.await??.0, expected_rgba);
    assert_eq!(h_arc1.await??.0, expected_rgba);
    assert_eq!(h_arc2.await??.0, expected_rgba);
    assert_eq!(h_box.await??.0, expected_rgba);

    while let Some(res) = set.join_next().await {
        let (blocks, _) = res??;
        assert_eq!(blocks, expected_r11);
    }

    Ok(())
}

/// 4. Concurrent 16-texture stress on `multi_thread` runtime with `options.with_jobs(8)`
///    normalization (verifying no nested pool creation and exact bit parity).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_16_texture_stress_with_jobs_normalization() -> TestResult {
    let dims = Dimensions::new(64, 64)?; // 256 blocks -> exercises parallel Rayon path
    let formats = [
        TextureFormat::Rgba8,
        TextureFormat::Rgb8,
        TextureFormat::Srgb8,
        TextureFormat::Rgb8A1,
        TextureFormat::Etc1,
        TextureFormat::R11,
        TextureFormat::SignedR11,
        TextureFormat::Rg11,
    ];

    let mut set = JoinSet::new();
    let mut expected = Vec::with_capacity(16);

    for i in 0..16usize {
        let fmt = formats[i % formats.len()];
        let rgba = make_rich_rgba(64, 64, i as u32 + 100);
        let jobs = if i % 4 == 0 { 1 } else { 8 };
        let opts = EncodeOptions::default()
            .with_effort(Effort::FAST)
            .with_jobs(jobs);
        let (sync_blocks, sync_stats) = encode_format(&rgba, dims, fmt, &opts.with_jobs(1))?;
        expected.push((sync_blocks, sync_stats));

        set.spawn(async move {
            let res = encode_format_async(rgba, dims, fmt, opts).await;
            (i, res)
        });
    }

    let mut completed = 0usize;
    while let Some(joined) = set.join_next().await {
        let (i, res) = joined?;
        let (blocks, stats) = res?;
        assert_eq!(blocks, expected[i].0, "texture {i} blocks mismatch");
        assert_eq!(stats, expected[i].1, "texture {i} stats mismatch");
        completed += 1;
    }
    assert_eq!(completed, 16);
    Ok(())
}

#[cfg(feature = "parallel")]
struct ThreadNameSpy {
    data: Vec<u8>,
    caller_tid: std::thread::ThreadId,
    observed_name: Arc<std::sync::Mutex<Option<String>>>,
}

#[cfg(feature = "parallel")]
impl AsRef<[u8]> for ThreadNameSpy {
    fn as_ref(&self) -> &[u8] {
        if std::thread::current().id() != self.caller_tid
            && let Ok(mut guard) = self.observed_name.lock()
        {
            *guard = std::thread::current().name().map(str::to_owned);
        }
        &self.data
    }
}

#[cfg(feature = "parallel")]
struct WorkerCallCounter {
    data: Vec<u8>,
    caller_tid: std::thread::ThreadId,
    worker_calls: Arc<AtomicUsize>,
}

#[cfg(feature = "parallel")]
impl AsRef<[u8]> for WorkerCallCounter {
    fn as_ref(&self) -> &[u8] {
        if std::thread::current().id() != self.caller_tid {
            self.worker_calls.fetch_add(1, Ordering::SeqCst);
        }
        &self.data
    }
}

struct PanickingBuf {
    data: Vec<u8>,
    panic_on_call: usize,
    calls: AtomicUsize,
}

impl AsRef<[u8]> for PanickingBuf {
    fn as_ref(&self) -> &[u8] {
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
        assert_ne!(
            n, self.panic_on_call,
            "intentional test panic inside AsRef on call {n}"
        );
        &self.data
    }
}

/// 5. Custom Rayon thread pool isolation, bounds validation, and worker thread naming proof.
#[cfg(feature = "parallel")]
#[tokio::test(flavor = "current_thread")]
async fn custom_rayon_pool_isolation_and_validation() -> TestResult {
    assert!(matches!(
        AsyncEncoder::with_threads(0),
        Err(EncodeError::ThreadPoolBuild(_))
    ));
    assert!(matches!(
        AsyncEncoder::with_threads(MAX_POOL_THREADS + 1),
        Err(EncodeError::ThreadPoolBuild(_))
    ));

    let enc = AsyncEncoder::with_threads(2)?;
    assert!(enc.pool().is_some());

    let dims = Dimensions::new(16, 16)?;
    let observed = Arc::new(std::sync::Mutex::new(None));
    let spy = ThreadNameSpy {
        data: make_rich_rgba(16, 16, 42),
        caller_tid: std::thread::current().id(),
        observed_name: Arc::clone(&observed),
    };
    let (blocks, _) = enc
        .encode_rgba8(
            spy,
            dims,
            EncodeOptions::default().with_effort(Effort::FAST),
        )
        .await?;
    assert_eq!(blocks.len(), dims.encoded_byte_len());

    let name = observed
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .unwrap_or_default();
    assert!(
        name.starts_with("etc2-rs-worker-"),
        "expected execution on named etc2-rs-worker-* pool, got '{name}'"
    );

    // Also verify `AsyncEncoder::from_pool` runs on the caller's custom pool.
    let custom_pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .thread_name(|idx| format!("custom-etc2-pool-{idx}"))
            .build()?,
    );
    let custom_enc = AsyncEncoder::from_pool(Arc::clone(&custom_pool));
    assert!(custom_enc.pool().is_some());
    let observed_custom = Arc::new(std::sync::Mutex::new(None));
    let spy_custom = ThreadNameSpy {
        data: make_rich_rgba(16, 16, 43),
        caller_tid: std::thread::current().id(),
        observed_name: Arc::clone(&observed_custom),
    };
    let _ = custom_enc
        .encode_rgba8(
            spy_custom,
            dims,
            EncodeOptions::default().with_effort(Effort::FAST),
        )
        .await?;
    let custom_name = observed_custom
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .unwrap_or_default();
    assert_eq!(custom_name, "custom-etc2-pool-0");
    Ok(())
}

/// 6. Fail-fast pre-dispatch validation rejects bad lengths and mismatched formats without
///    touching the worker pool.
#[tokio::test(flavor = "current_thread")]
async fn fail_fast_pre_dispatch_validation_never_touches_worker_pool() -> TestResult {
    let dims = Dimensions::new(16, 16)?;
    let opts = EncodeOptions::default();

    #[cfg(feature = "parallel")]
    let (enc, release_barrier) = {
        let enc = AsyncEncoder::with_threads(1)?;
        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let entered_w = Arc::clone(&entered);
        let release_w = Arc::clone(&release);
        if let Some(pool) = enc.pool() {
            pool.spawn(move || {
                entered_w.wait();
                release_w.wait();
            });
        }
        // Wait until the sole worker thread is blocked on `release`.
        entered.wait();
        (enc, Some(release))
    };

    #[cfg(not(feature = "parallel"))]
    let (enc, release_barrier) = (
        AsyncEncoder::global(),
        Option::<Arc<std::sync::Barrier>>::None,
    );

    // Every invalid call below MUST fail fast within 50 ms even while the sole worker is blocked!
    let quick = Duration::from_millis(50);

    let r1 = tokio::time::timeout(quick, enc.encode_rgba8(vec![0u8; 4], dims, opts)).await?;
    assert!(matches!(r1, Err(EncodeError::InputSizeMismatch { .. })));

    let r2 = tokio::time::timeout(
        quick,
        enc.encode_r11_f32(
            vec![0.0f32; dims.r11_sample_len()],
            dims,
            TextureFormat::Rgba8,
            opts,
        ),
    )
    .await?;
    assert!(matches!(r2, Err(EncodeError::UnsupportedFormat { .. })));

    let r3 = tokio::time::timeout(
        quick,
        enc.encode_rg11_f32(vec![0.0f32; 2], dims, TextureFormat::Rg11, opts),
    )
    .await?;
    assert!(matches!(r3, Err(EncodeError::InputSizeMismatch { .. })));

    let r4 = tokio::time::timeout(quick, enc.decode_rgba8(vec![0u8; 1], dims)).await?;
    assert!(matches!(r4, Err(EncodeError::InputSizeMismatch { .. })));

    let r5 = tokio::time::timeout(
        quick,
        enc.decode_r11_f32(vec![0u8; 1], dims, TextureFormat::Rg11),
    )
    .await?;
    assert!(matches!(r5, Err(EncodeError::UnsupportedFormat { .. })));

    let r6 = tokio::time::timeout(
        quick,
        enc.decode_rg11_f32(vec![0u8; 1], dims, TextureFormat::SignedR11),
    )
    .await?;
    assert!(matches!(r6, Err(EncodeError::UnsupportedFormat { .. })));

    if let Some(release) = release_barrier {
        release.wait();
    }
    Ok(())
}

/// 7. Queued cancellation, mid-flight `tokio::time::timeout` cancellation, and panicking `AsRef`
///    containment (`Err(EncodeError::TaskPanicked)` + healthy subsequent encodes).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queued_cancellation_midflight_timeout_and_panic_containment() -> TestResult {
    // Part A (parallel): queued cancellation on a 1-thread pool executes 0 worker invocations.
    #[cfg(feature = "parallel")]
    {
        let enc = AsyncEncoder::with_threads(1)?;
        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let entered_w = Arc::clone(&entered);
        let release_w = Arc::clone(&release);
        if let Some(pool) = enc.pool() {
            pool.spawn(move || {
                entered_w.wait();
                release_w.wait();
            });
        }
        entered.wait();

        let dims = Dimensions::new(32, 32)?;
        let worker_calls = Arc::new(AtomicUsize::new(0));
        let buf = WorkerCallCounter {
            data: make_rich_rgba(32, 32, 5),
            caller_tid: std::thread::current().id(),
            worker_calls: Arc::clone(&worker_calls),
        };

        // Start the future and time it out quickly so it is queued on the blocked 1-thread pool
        // and then dropped while still queued!
        let timed = tokio::time::timeout(
            Duration::from_millis(10),
            enc.encode_rgba8(
                buf,
                dims,
                EncodeOptions::default().with_effort(Effort::FAST),
            ),
        )
        .await;
        assert!(
            timed.is_err(),
            "queued encode must time out while pool is blocked"
        );

        // Release the blocked worker and drain the pool with a healthy follow-up encode.
        release.wait();
        let (ok_blocks, _) = enc
            .encode_rgba8(
                make_rich_rgba(8, 8, 6),
                Dimensions::new(8, 8)?,
                EncodeOptions::default().with_effort(Effort::FAST),
            )
            .await?;
        assert_eq!(ok_blocks.len(), Dimensions::new(8, 8)?.encoded_byte_len());
        assert_eq!(
            worker_calls.load(Ordering::SeqCst),
            0,
            "cancelled queued task must not invoke AsRef on the worker thread"
        );
    }

    // Part B: mid-flight timeout cancellation on a heavy 256x256 Effort::MAX encode.
    let dims_heavy = Dimensions::new(256, 256)?;
    let heavy_rgba = make_rich_rgba(256, 256, 99);
    let enc = AsyncEncoder::global();
    let timed_out = tokio::time::timeout(
        Duration::from_millis(1),
        enc.encode_rgba8(
            heavy_rgba,
            dims_heavy,
            EncodeOptions::default().with_effort(Effort::MAX),
        ),
    )
    .await;
    assert!(
        timed_out.is_err(),
        "expected 1 ms timeout on 256x256 Effort::MAX encode to trigger mid-flight cancellation"
    );

    // Follow-up encode on same encoder succeeds cleanly.
    let dims_small = Dimensions::new(16, 16)?;
    let small_rgba = make_rich_rgba(16, 16, 10);
    let opts = EncodeOptions::default().with_effort(Effort::FAST);
    let (async_ok, _) = enc
        .encode_rgba8(small_rgba.clone(), dims_small, opts)
        .await?;
    let (sync_ok, _) = encode_rgba8(&small_rgba, dims_small, &opts)?;
    assert_eq!(async_ok, sync_ok);

    // Part C: panicking AsRef containment (both pre-dispatch AND inside the worker thread).
    #[cfg(feature = "parallel")]
    let panic_enc = AsyncEncoder::with_threads(1)?;
    #[cfg(not(feature = "parallel"))]
    let panic_enc = AsyncEncoder::global();

    // Pre-dispatch panic (call 0)
    let p0 = PanickingBuf {
        data: small_rgba.clone(),
        panic_on_call: 0,
        calls: AtomicUsize::new(0),
    };
    let err0 = panic_enc.encode_rgba8(p0, dims_small, opts).await;
    assert_eq!(err0, Err(EncodeError::TaskPanicked));

    // In-worker panic (call 1, after pre-dispatch length validation succeeded)
    let p1 = PanickingBuf {
        data: small_rgba.clone(),
        panic_on_call: 1,
        calls: AtomicUsize::new(0),
    };
    let err1 = panic_enc.encode_rgba8(p1, dims_small, opts).await;
    assert_eq!(err1, Err(EncodeError::TaskPanicked));

    // Confirm the encoder and worker pool remain completely healthy after both panics!
    let (after_panic, _) = panic_enc.encode_rgba8(small_rgba, dims_small, opts).await?;
    assert_eq!(after_panic, sync_ok);

    Ok(())
}
