//! Quality gates for all 11 formats, sRGB linear-light MSE advantage, and `NormalXyz` angular error.

use std::error::Error;

use etc2_rs::{
    Dimensions, Effort, EncodeOptions, ErrorMetric, TextureFormat, decode_format_rgba8,
    decode_r11_f32, decode_rg11_f32, encode_format, encode_r11_f32, encode_rg11_f32,
    srgb_u8_to_linear_f32,
};

type TestResult = Result<(), Box<dyn Error>>;

fn psnr_u8_channels(src: &[u8], dec: &[u8], channels: usize) -> f64 {
    let n_px = src.len() / 4;
    let mut sse = 0.0f64;
    for i in 0..n_px {
        let o = i * 4;
        for ch in 0..channels {
            let d = f64::from(src[o + ch]) - f64::from(dec[o + ch]);
            sse += d * d;
        }
    }
    let mse = sse / (n_px as f64 * channels as f64);
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

fn psnr_f32(src: &[f32], dec: &[f32], peak: f64) -> f64 {
    let mut sse = 0.0f64;
    for (&a, &b) in src.iter().zip(dec.iter()) {
        let d = f64::from(a) - f64::from(b);
        sse += d * d;
    }
    let mse = sse / (src.len() as f64);
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (peak * peak / mse).log10()
    }
}

/// Generates a 128x128 tangent-space sphere normal map (unit normals on a hemisphere with
/// smooth curvature + surface bumps + grazing silhouette).
fn build_sphere_normal_map(w: u32, h: u32) -> (Vec<[f64; 3]>, Vec<u8>, Vec<f32>, Vec<f32>) {
    let n = (w * h) as usize;
    let mut normals = Vec::with_capacity(n);
    let mut rgba = Vec::with_capacity(n * 4);
    let mut rg_unsigned = Vec::with_capacity(n * 2);
    let mut rg_signed = Vec::with_capacity(n * 2);

    let cx = f64::from(w) * 0.5;
    let cy = f64::from(h) * 0.5;
    let radius = 54.0f64;

    for y in 0..h {
        for x in 0..w {
            let dx = (f64::from(x) + 0.5 - cx) / radius;
            let dy = (f64::from(y) + 0.5 - cy) / radius;
            let r2 = dx * dx + dy * dy;

            // Classic 128x128 tangent-space sphere normal map:
            // unit sphere inside r <= 0.85 (grazing up to ~58 deg), flat (0,0,1) surround.
            let (mut nx, mut ny, mut nz) = if r2 <= 0.85 * 0.85 {
                (dx, dy, (1.0f64 - r2).sqrt())
            } else {
                (0.0, 0.0, 1.0)
            };
            let inv_l = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
            nx *= inv_l;
            ny *= inv_l;
            nz *= inv_l;

            normals.push([nx, ny, nz]);
            rgba.push(((nx * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8);
            rgba.push(((ny * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8);
            rgba.push(((nz * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8);
            rgba.push(255);

            rg_unsigned.push((nx * 0.5 + 0.5) as f32);
            rg_unsigned.push((ny * 0.5 + 0.5) as f32);

            rg_signed.push(nx as f32);
            rg_signed.push(ny as f32);
        }
    }

    (normals, rgba, rg_unsigned, rg_signed)
}

fn mean_angular_error_deg_rgb8(src_rgba: &[u8], dec_rgba: &[u8]) -> f64 {
    let n_px = src_rgba.len() / 4;
    let mut sum_deg = 0.0f64;
    for i in 0..n_px {
        let o = i * 4;
        let to_unit = |r: u8, g: u8, b: u8| -> [f64; 3] {
            let x = f64::from(r) * (2.0 / 255.0) - 1.0;
            let y = f64::from(g) * (2.0 / 255.0) - 1.0;
            let z = f64::from(b) * (2.0 / 255.0) - 1.0;
            let l = (x * x + y * y + z * z).sqrt().max(1e-12);
            [x / l, y / l, z / l]
        };
        let u = to_unit(src_rgba[o], src_rgba[o + 1], src_rgba[o + 2]);
        let v = to_unit(dec_rgba[o], dec_rgba[o + 1], dec_rgba[o + 2]);
        let dot = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]).clamp(-1.0, 1.0);
        sum_deg += dot.acos().to_degrees();
    }
    sum_deg / (n_px as f64)
}

fn angular_error_stats_rg(src_normals: &[[f64; 3]], dec_rg: &[f32], signed: bool) -> (f64, f64) {
    let mut sum_deg = 0.0f64;
    let mut sum_sq = 0.0f64;
    for (i, &u) in src_normals.iter().enumerate() {
        let (nx, ny) = if signed {
            (f64::from(dec_rg[i * 2]), f64::from(dec_rg[i * 2 + 1]))
        } else {
            (
                f64::from(dec_rg[i * 2]) * 2.0 - 1.0,
                f64::from(dec_rg[i * 2 + 1]) * 2.0 - 1.0,
            )
        };
        let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
        let l = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
        let v = [nx / l, ny / l, nz / l];
        let dot = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]).clamp(-1.0, 1.0);
        let deg = dot.acos().to_degrees();
        sum_deg += deg;
        sum_sq += deg * deg;
    }
    let n = src_normals.len() as f64;
    (sum_deg / n, (sum_sq / n).sqrt())
}

#[test]
fn normalxyz_strictly_beats_rgb_on_128x128_sphere_normal_map() -> TestResult {
    let dims = Dimensions::new(128, 128)?;
    let (normals, rgba, rg_u, rg_s) = build_sphere_normal_map(128, 128);

    // 1. RGB8: NormalXyz vs Rgb (numeric)
    let (blk_rgb, _) = encode_format(
        &rgba,
        dims,
        TextureFormat::Rgb8,
        &EncodeOptions::default()
            .with_effort(Effort::DEFAULT)
            .with_metric(ErrorMetric::Rgb),
    )?;
    let (blk_nrm, _) = encode_format(
        &rgba,
        dims,
        TextureFormat::Rgb8,
        &EncodeOptions::default()
            .with_effort(Effort::DEFAULT)
            .with_metric(ErrorMetric::NormalXyz),
    )?;
    let dec_rgb = decode_format_rgba8(&blk_rgb, dims, TextureFormat::Rgb8)?;
    let dec_nrm = decode_format_rgba8(&blk_nrm, dims, TextureFormat::Rgb8)?;

    let err_rgb8_numeric = mean_angular_error_deg_rgb8(&rgba, &dec_rgb);
    let err_rgb8_normalxyz = mean_angular_error_deg_rgb8(&rgba, &dec_nrm);

    assert!(
        err_rgb8_normalxyz < err_rgb8_numeric,
        "RGB8 NormalXyz ({err_rgb8_normalxyz:.4} deg) must strictly beat Rgb/numeric ({err_rgb8_numeric:.4} deg)"
    );
    assert!(
        err_rgb8_normalxyz < 0.5,
        "RGB8 NormalXyz mean angular error {err_rgb8_normalxyz:.4} deg >= 0.5 deg"
    );

    // 2. RG11: NormalXyz vs Rgb
    let (rg11_rgb_blk, _) = encode_rg11_f32(
        &rg_u,
        dims,
        TextureFormat::Rg11,
        &EncodeOptions::default()
            .with_effort(Effort::DEFAULT)
            .with_metric(ErrorMetric::Rgb),
    )?;
    let (rg11_nrm_blk, _) = encode_rg11_f32(
        &rg_u,
        dims,
        TextureFormat::Rg11,
        &EncodeOptions::default()
            .with_effort(Effort::DEFAULT)
            .with_metric(ErrorMetric::NormalXyz),
    )?;
    let dec_rg11_rgb = decode_rg11_f32(&rg11_rgb_blk, dims, TextureFormat::Rg11)?;
    let dec_rg11_nrm = decode_rg11_f32(&rg11_nrm_blk, dims, TextureFormat::Rg11)?;
    let (err_rg11_rgb, rms_rg11_rgb) = angular_error_stats_rg(&normals, &dec_rg11_rgb, false);
    let (err_rg11_nrm, rms_rg11_nrm) = angular_error_stats_rg(&normals, &dec_rg11_nrm, false);
    assert!(
        rms_rg11_nrm < rms_rg11_rgb,
        "RG11 NormalXyz RMS ({rms_rg11_nrm:.4} deg) must strictly beat Rgb ({rms_rg11_rgb:.4} deg)"
    );
    assert!(
        err_rg11_nrm < 0.15,
        "RG11 NormalXyz mean angular error {err_rg11_nrm:.4} deg >= 0.15 deg"
    );

    // 3. SIGNED_RG11: NormalXyz vs Rgb
    let (srg11_rgb_blk, _) = encode_rg11_f32(
        &rg_s,
        dims,
        TextureFormat::SignedRg11,
        &EncodeOptions::default()
            .with_effort(Effort::DEFAULT)
            .with_metric(ErrorMetric::Rgb),
    )?;
    let (srg11_nrm_blk, _) = encode_rg11_f32(
        &rg_s,
        dims,
        TextureFormat::SignedRg11,
        &EncodeOptions::default()
            .with_effort(Effort::DEFAULT)
            .with_metric(ErrorMetric::NormalXyz),
    )?;
    let (err_srg11_rgb, rms_srg11_rgb) = angular_error_stats_rg(
        &normals,
        &decode_rg11_f32(&srg11_rgb_blk, dims, TextureFormat::SignedRg11)?,
        true,
    );
    let (err_srg11_nrm, rms_srg11_nrm) = angular_error_stats_rg(
        &normals,
        &decode_rg11_f32(&srg11_nrm_blk, dims, TextureFormat::SignedRg11)?,
        true,
    );
    assert!(
        rms_srg11_nrm < rms_srg11_rgb,
        "SIGNED_RG11 NormalXyz RMS ({rms_srg11_nrm:.4} deg) must strictly beat Rgb ({rms_srg11_rgb:.4} deg)"
    );
    assert!(
        err_srg11_nrm < 0.15,
        "SIGNED_RG11 NormalXyz mean angular error {err_srg11_nrm:.4} deg >= 0.15 deg"
    );
    let _ = (err_rg11_rgb, err_srg11_rgb);
    Ok(())
}

#[test]
fn srgb8_beats_rgb8_in_linear_light_mse_on_dark_bright_pattern() -> TestResult {
    let dims = Dimensions::new(64, 64)?;
    let mut rgba = vec![0u8; dims.rgba_byte_len()];
    for y in 0..64u32 {
        for x in 0..64u32 {
            let off = ((y * 64 + x) * 4) as usize;
            // Mix deep shadows (8..38) and bright specular highlights (200..255) inside every 4x4 block!
            let lx = x & 3;
            let ly = y & 3;
            let (r, g, b) = if (lx + ly) < 3 {
                (
                    (8 + ((x * 5 + y * 3) % 30)) as u8,
                    (12 + ((x * 3 + y * 7) % 28)) as u8,
                    (16 + ((x + y) % 24)) as u8,
                )
            } else if lx == 3 && ly == 3 {
                (252, 240, 224)
            } else {
                (
                    (202 + ((x * 7 + y * 5) % 52)) as u8,
                    (195 + ((x * 11 + y * 3) % 58)) as u8,
                    (185 + ((x * 3 + y * 13) % 68)) as u8,
                )
            };
            rgba[off] = r;
            rgba[off + 1] = g;
            rgba[off + 2] = b;
            rgba[off + 3] = 255;
        }
    }

    let opts = EncodeOptions::default()
        .with_effort(Effort::DEFAULT)
        .with_metric(ErrorMetric::Rgb);
    let (blk_rgb8, _) = encode_format(&rgba, dims, TextureFormat::Rgb8, &opts)?;
    let (blk_srgb8, _) = encode_format(&rgba, dims, TextureFormat::Srgb8, &opts)?;

    let dec_rgb8 = decode_format_rgba8(&blk_rgb8, dims, TextureFormat::Rgb8)?;
    let dec_srgb8 = decode_format_rgba8(&blk_srgb8, dims, TextureFormat::Srgb8)?;

    let linear_mse = |dec: &[u8]| -> f64 {
        let mut sse = 0.0f64;
        for (s, d) in rgba.as_chunks::<4>().0.iter().zip(dec.as_chunks::<4>().0) {
            for ch in 0..3 {
                let ls = f64::from(srgb_u8_to_linear_f32(s[ch]));
                let ld = f64::from(srgb_u8_to_linear_f32(d[ch]));
                let diff = ls - ld;
                sse += diff * diff;
            }
        }
        sse / ((rgba.len() / 4) as f64 * 3.0)
    };

    let mse_rgb8 = linear_mse(&dec_rgb8);
    let mse_srgb8 = linear_mse(&dec_srgb8);
    assert!(
        mse_srgb8 <= mse_rgb8,
        "SRGB8 linear-light MSE ({mse_srgb8:.6e}) must be <= RGB8 ({mse_rgb8:.6e})"
    );
    Ok(())
}

#[test]
fn psnr_gates_across_all_11_formats_at_default_effort() -> TestResult {
    let dims = Dimensions::new(128, 128)?;
    let mut rgba = vec![0u8; dims.rgba_byte_len()];
    let mut r11_u = vec![0.0f32; dims.r11_sample_len()];
    let mut r11_s = vec![0.0f32; dims.r11_sample_len()];
    let mut rg11_u = vec![0.0f32; dims.rg11_sample_len()];
    let mut rg11_s = vec![0.0f32; dims.rg11_sample_len()];

    let cx = 64.0f64;
    let cy = 64.0f64;
    for y in 0..128u32 {
        for x in 0..128u32 {
            let fx = f64::from(x) - cx;
            let fy = f64::from(y) - cy;
            let dist = (fx * fx + fy * fy).sqrt();
            let angle = fy.atan2(fx);

            let rf = (0.5 + 0.35 * (fx * 0.06).sin() + 0.12 * (angle * 6.0).cos()).clamp(0.0, 1.0);
            let gf = (0.5 + 0.35 * (fy * 0.05).cos() + 0.10 * (dist * 0.18).sin()).clamp(0.0, 1.0);
            let bf = (0.5 + 0.30 * ((fx + fy) * 0.04).sin()).clamp(0.0, 1.0);
            let af = if dist <= 46.0 {
                1.0
            } else if dist >= 50.0 {
                0.0
            } else {
                1.0 - (dist - 46.0) / 4.0
            };

            let idx = (y * 128 + x) as usize;
            let o = idx * 4;
            rgba[o] = (rf * 255.0).round() as u8;
            rgba[o + 1] = (gf * 255.0).round() as u8;
            rgba[o + 2] = (bf * 255.0).round() as u8;
            rgba[o + 3] = (af * 255.0).round() as u8;

            r11_u[idx] = rf as f32;
            r11_s[idx] = (rf * 2.0 - 1.0) as f32;
            rg11_u[idx * 2] = rf as f32;
            rg11_u[idx * 2 + 1] = gf as f32;
            rg11_s[idx * 2] = (rf * 2.0 - 1.0) as f32;
            rg11_s[idx * 2 + 1] = (gf * 2.0 - 1.0) as f32;
        }
    }

    let opts = EncodeOptions::default()
        .with_effort(Effort::DEFAULT)
        .with_metric(ErrorMetric::Rgb);

    // RGB/RGBA formats PSNR gates
    for &(fmt, min_rgb_db) in &[
        (TextureFormat::Etc1, 35.0),
        (TextureFormat::Rgb8, 40.0),
        (TextureFormat::Srgb8, 39.0),
        (TextureFormat::Rgba8, 40.0),
        (TextureFormat::Srgba8, 39.0),
    ] {
        let (blocks, _) = encode_format(&rgba, dims, fmt, &opts)?;
        let dec = decode_format_rgba8(&blocks, dims, fmt)?;
        let rgb_psnr = psnr_u8_channels(&rgba, &dec, 3);
        assert!(
            rgb_psnr >= min_rgb_db,
            "{fmt} RGB PSNR {rgb_psnr:.2} dB < {min_rgb_db:.1} dB"
        );
    }

    // Punch-through alpha formats: opaque-pixel RGB PSNR + 100% binary alpha match
    for fmt in [TextureFormat::Rgb8A1, TextureFormat::Srgb8A1] {
        let (blocks, _) = encode_format(&rgba, dims, fmt, &opts)?;
        let dec = decode_format_rgba8(&blocks, dims, fmt)?;
        let mut opaque_sse = 0.0f64;
        let mut opaque_count = 0usize;
        for (s, d) in rgba.as_chunks::<4>().0.iter().zip(dec.as_chunks::<4>().0) {
            let exp_a = if s[3] >= 128 { 255 } else { 0 };
            assert_eq!(d[3], exp_a);
            if exp_a == 255 {
                opaque_count += 1;
                for ch in 0..3 {
                    let diff = f64::from(s[ch]) - f64::from(d[ch]);
                    opaque_sse += diff * diff;
                }
            }
        }
        let mse = opaque_sse / (opaque_count as f64 * 3.0);
        let psnr = 10.0 * (255.0 * 255.0 / mse).log10();
        assert!(psnr >= 38.0, "{fmt} opaque RGB PSNR {psnr:.2} dB < 38.0 dB");
    }

    // 11-bit EAC f32 PSNR gates (R11, SignedR11, Rg11, SignedRg11)
    let (b_r11, _) = encode_r11_f32(&r11_u, dims, TextureFormat::R11, &opts)?;
    let p_r11 = psnr_f32(
        &r11_u,
        &decode_r11_f32(&b_r11, dims, TextureFormat::R11)?,
        1.0,
    );
    assert!(p_r11 >= 48.0, "R11 PSNR {p_r11:.2} dB < 48.0 dB");

    let (b_sr11, _) = encode_r11_f32(&r11_s, dims, TextureFormat::SignedR11, &opts)?;
    let p_sr11 = psnr_f32(
        &r11_s,
        &decode_r11_f32(&b_sr11, dims, TextureFormat::SignedR11)?,
        2.0,
    );
    assert!(p_sr11 >= 48.0, "SIGNED_R11 PSNR {p_sr11:.2} dB < 48.0 dB");

    let (b_rg11, _) = encode_rg11_f32(&rg11_u, dims, TextureFormat::Rg11, &opts)?;
    let p_rg11 = psnr_f32(
        &rg11_u,
        &decode_rg11_f32(&b_rg11, dims, TextureFormat::Rg11)?,
        1.0,
    );
    assert!(p_rg11 >= 48.0, "RG11 PSNR {p_rg11:.2} dB < 48.0 dB");

    let (b_srg11, _) = encode_rg11_f32(&rg11_s, dims, TextureFormat::SignedRg11, &opts)?;
    let p_srg11 = psnr_f32(
        &rg11_s,
        &decode_rg11_f32(&b_srg11, dims, TextureFormat::SignedRg11)?,
        2.0,
    );
    assert!(
        p_srg11 >= 48.0,
        "SIGNED_RG11 PSNR {p_srg11:.2} dB < 48.0 dB"
    );
    Ok(())
}
