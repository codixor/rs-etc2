//! Synthetic PSNR quality gate, mode diversity, and effort-scaling tests.

use std::error::Error;

use etc2_rs::{Dimensions, Effort, EncodeOptions, ErrorMetric, decode_rgba8, encode_rgba8};

type TestResult = Result<(), Box<dyn Error>>;

fn compute_psnr_rgb_and_alpha(src: &[u8], dec: &[u8]) -> (f64, f64) {
    let mut rgb_sse = 0.0f64;
    let mut alpha_sse = 0.0f64;
    let n_px = src.len() / 4;

    for i in 0..n_px {
        let o = i * 4;
        for ch in 0..3 {
            let d = f64::from(src[o + ch]) - f64::from(dec[o + ch]);
            rgb_sse += d * d;
        }
        let da = f64::from(src[o + 3]) - f64::from(dec[o + 3]);
        alpha_sse += da * da;
    }

    let rgb_mse = rgb_sse / (n_px as f64 * 3.0);
    let alpha_mse = alpha_sse / (n_px as f64);

    let rgb_psnr = if rgb_mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0f64 * 255.0 / rgb_mse).log10()
    };
    let alpha_psnr = if alpha_mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0f64 * 255.0 / alpha_mse).log10()
    };
    (rgb_psnr, alpha_psnr)
}

/// Generates a rich 128x128 synthetic avatar/eye test image containing:
/// - Smooth skin-like gradients
/// - Concentric iris rings + dark pupil
/// - Sharp dark eyelash strokes on light sclera
/// - Feathered circular alpha silhouette
fn build_synthetic_eye_atlas(w: u32, h: u32) -> Vec<u8> {
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    let cx = f64::from(w) * 0.5;
    let cy = f64::from(h) * 0.5;
    let radius = f64::from(w.min(h)) * 0.42;

    for y in 0..h {
        for x in 0..w {
            let fx = f64::from(x) - cx;
            let fy = f64::from(y) - cy;
            let dist = (fx * fx + fy * fy).sqrt();
            let angle = fy.atan2(fx);

            // Antialiased 2px circular alpha silhouette (matches real eye/portrait AA edges)
            let alpha = if dist <= radius - 1.0 {
                255.0
            } else if dist >= radius + 1.0 {
                0.0
            } else {
                255.0 * (1.0 - (dist - (radius - 1.0)) / 2.0)
            };

            let (r, g, b) = if dist < radius * 0.25 {
                // Dark pupil
                (18.0 + dist * 0.4, 15.0 + dist * 0.3, 14.0 + dist * 0.3)
            } else if dist < radius * 0.62 {
                // Rich textured brown/hazel iris with radial fibers
                let fiber = (angle * 24.0).sin() * 14.0 + (dist * 0.7).cos() * 8.0;
                (
                    (118.0 + fiber).clamp(20.0, 240.0),
                    (78.0 + fiber * 0.7).clamp(15.0, 220.0),
                    (46.0 + fiber * 0.4).clamp(10.0, 200.0),
                )
            } else {
                // Warm shaded sclera + thin sharp upper lash arc
                let shade = ((fx / radius) * 18.0 + (fy / radius) * 24.0).clamp(-35.0, 35.0);
                let on_lash = fy < -radius * 0.58 && (dist - radius * 0.85).abs() < 1.6;
                if on_lash {
                    (22.0, 18.0, 20.0)
                } else {
                    (
                        (236.0 - shade).clamp(0.0, 255.0),
                        (228.0 - shade).clamp(0.0, 255.0),
                        (224.0 - shade).clamp(0.0, 255.0),
                    )
                }
            };

            let off = ((y * w + x) * 4) as usize;
            rgba[off] = r.round().clamp(0.0, 255.0) as u8;
            rgba[off + 1] = g.round().clamp(0.0, 255.0) as u8;
            rgba[off + 2] = b.round().clamp(0.0, 255.0) as u8;
            rgba[off + 3] = alpha.round().clamp(0.0, 255.0) as u8;
        }
    }
    rgba
}

#[test]
fn synthetic_psnr_and_effort_scaling_gate() -> TestResult {
    let dims = Dimensions::new(256, 256)?;
    let rgba = build_synthetic_eye_atlas(256, 256);

    let (b10, _) = encode_rgba8(
        &rgba,
        dims,
        &EncodeOptions::default()
            .with_effort(Effort::FAST)
            .with_metric(ErrorMetric::Rgb),
    )?;
    let (b40, stats40) = encode_rgba8(
        &rgba,
        dims,
        &EncodeOptions::default()
            .with_effort(Effort::DEFAULT)
            .with_metric(ErrorMetric::Rgb),
    )?;
    let (b70, _) = encode_rgba8(
        &rgba,
        dims,
        &EncodeOptions::default()
            .with_effort(Effort::HIGH)
            .with_metric(ErrorMetric::Rgb),
    )?;

    let (rgb10, a10) = compute_psnr_rgb_and_alpha(&rgba, &decode_rgba8(&b10, dims)?);
    let (rgb40, a40) = compute_psnr_rgb_and_alpha(&rgba, &decode_rgba8(&b40, dims)?);
    let (rgb70, a70) = compute_psnr_rgb_and_alpha(&rgba, &decode_rgba8(&b70, dims)?);

    assert!(
        rgb40 >= 38.0,
        "effort 40 synthetic RGB PSNR {rgb40:.2} dB < 38.0 dB"
    );
    assert!(
        a40 >= 49.0,
        "effort 40 synthetic Alpha PSNR {a40:.2} dB < 49.0 dB"
    );
    assert!(
        rgb40 >= rgb10 - 0.05,
        "effort 40 ({rgb40:.2} dB) should match/beat effort 10 ({rgb10:.2} dB)"
    );
    assert!(
        rgb70 >= rgb40 - 0.05,
        "effort 70 ({rgb70:.2} dB) should match/beat effort 40 ({rgb40:.2} dB)"
    );
    assert!(
        a40 >= a10 - 0.05 && a70 >= a40 - 0.05,
        "alpha PSNR should scale monotonically: e10={a10:.2}, e40={a40:.2}, e70={a70:.2}"
    );

    // Ensure multiple ETC2 modes are genuinely utilized (not degenerate Planar-only).
    assert!(stats40.planar_blocks > 0);
    assert!(stats40.differential_blocks > 0);
    assert!(stats40.t_blocks + stats40.h_blocks + stats40.individual_blocks > 0);
    Ok(())
}
