//! Spec round-trip, mode coverage, edge clamping, determinism, and error-handling tests.

use std::error::Error;

use etc2_rs::{
    Block4x4, BlockWeights, Dimensions, Effort, EncodeError, EncodeOptions, ErrorMetric, RgbMode,
    classify_block_mode, decode_block, decode_rgba8, decode_rgba8_into, encode_block, encode_rgba8,
    encode_rgba8_into,
};

type TestResult = Result<(), Box<dyn Error>>;

fn block_rgb_mse(a: &Block4x4, b: &Block4x4) -> f64 {
    let mut sum = 0.0f64;
    for p in 0..16 {
        let dr = f64::from(a.r[p]) - f64::from(b.r[p]);
        let dg = f64::from(a.g[p]) - f64::from(b.g[p]);
        let db = f64::from(a.b[p]) - f64::from(b.b[p]);
        sum += dr * dr + dg * dg + db * db;
    }
    sum / 48.0
}

fn block_alpha_mse(a: &Block4x4, b: &Block4x4) -> f64 {
    let mut sum = 0.0f64;
    for p in 0..16 {
        let da = f64::from(a.a[p]) - f64::from(b.a[p]);
        sum += da * da;
    }
    sum / 16.0
}

#[test]
fn constant_alpha_is_exact_for_all_256_values() {
    let opts = EncodeOptions::default();
    for a_val in 0u8..=255 {
        let blk = Block4x4 {
            r: [100; 16],
            g: [150; 16],
            b: [200; 16],
            a: [a_val; 16],
        };
        let (encoded, _) = encode_block(&blk, &opts);
        // Fast path contract: base = a_val, mult = 0, tbl = 13, codes = [4; 16]
        assert_eq!(encoded[0], a_val);
        assert_eq!(encoded[1], 13);
        let decoded = decode_block(&encoded);
        assert_eq!(decoded.a, [a_val; 16]);
    }
}

#[test]
fn eac_alpha_handles_gradients_and_antialiased_edges() {
    let opts = EncodeOptions::default().with_effort(Effort::DEFAULT);

    // Full-range 0..255 16-level ramp (theoretical 8-level scalar quantizer lower bound is 72.25).
    let mut grad_a = [0u8; 16];
    for (p, dst) in grad_a.iter_mut().enumerate() {
        *dst = (p * 17) as u8;
    }
    let blk_grad = Block4x4 {
        r: [128; 16],
        g: [128; 16],
        b: [128; 16],
        a: grad_a,
    };
    let (enc_g, _) = encode_block(&blk_grad, &opts);
    let dec_g = decode_block(&enc_g);
    let grad_mse = block_alpha_mse(&blk_grad, &dec_g);
    assert!(
        grad_mse < 95.0,
        "full-range gradient alpha MSE too high: {grad_mse}"
    );

    // Moderate 60-unit smooth alpha ramp (100..=160 step 4) should achieve near-lossless MSE.
    let mut soft_a = [0u8; 16];
    for (p, dst) in soft_a.iter_mut().enumerate() {
        *dst = (100 + p * 4) as u8;
    }
    let blk_soft = Block4x4 {
        r: [128; 16],
        g: [128; 16],
        b: [128; 16],
        a: soft_a,
    };
    let (enc_s, _) = encode_block(&blk_soft, &opts);
    let dec_s = decode_block(&enc_s);
    let soft_mse = block_alpha_mse(&blk_soft, &dec_s);
    assert!(
        soft_mse < 6.0,
        "soft gradient alpha MSE too high: {soft_mse}"
    );

    // Hard antialiased edge: 0, 18, 128, 236, 255
    let edge_a = [
        0, 0, 0, 18, 0, 18, 128, 236, 18, 128, 236, 255, 128, 236, 255, 255,
    ];
    let blk_edge = Block4x4 {
        r: [200; 16],
        g: [160; 16],
        b: [140; 16],
        a: edge_a,
    };
    let (enc_e, _) = encode_block(&blk_edge, &opts);
    let dec_e = decode_block(&enc_e);
    let edge_mse = block_alpha_mse(&blk_edge, &dec_e);
    // Exhaustive global optimum over all 61,440 (base, mult, tbl) triples is 24.5625.
    assert!(
        edge_mse < 26.0,
        "edge alpha MSE too high (global opt = 24.5625): {edge_mse}"
    );
}

#[test]
fn all_five_rgb_modes_are_exercised_and_classified_consistently() {
    let opts = EncodeOptions::default()
        .with_effort(Effort::DEFAULT)
        .with_metric(ErrorMetric::Rgb);

    // 1. Planar: smooth diagonal color gradient
    let mut planar_px = [[0u8; 4]; 16];
    for y in 0..4 {
        for x in 0..4 {
            planar_px[y * 4 + x] = [
                (40 + x * 48 + y * 12) as u8,
                (30 + x * 20 + y * 50) as u8,
                (200 - x * 30 - y * 20) as u8,
                255,
            ];
        }
    }
    let b_planar = Block4x4::from_row_major_rgba(&planar_px);
    let (enc_p, mode_p) = encode_block(&b_planar, &opts);
    assert_eq!(classify_block_mode(&enc_p), mode_p);
    assert_eq!(mode_p, RgbMode::Planar);
    assert!(block_rgb_mse(&b_planar, &decode_block(&enc_p)) < 4.0);

    // 2. Differential: two nearby 5-bit base colors with luminance modulation
    let mut diff_px = [[0u8; 4]; 16];
    for y in 0..4 {
        for x in 0..4 {
            let base = if x < 2 { [115, 99, 82] } else { [123, 107, 90] };
            let m: i32 = match (x + y) & 3 {
                0 => 2,
                1 => 8,
                2 => -2,
                _ => -8,
            };
            diff_px[y * 4 + x] = [
                (base[0] + m) as u8,
                (base[1] + m) as u8,
                (base[2] + m) as u8,
                255,
            ];
        }
    }
    let b_diff = Block4x4::from_row_major_rgba(&diff_px);
    let (enc_d, mode_d) = encode_block(&b_diff, &opts);
    assert_eq!(classify_block_mode(&enc_d), mode_d);
    assert_eq!(mode_d, RgbMode::Differential);
    assert!(block_rgb_mse(&b_diff, &decode_block(&enc_d)) < 1.0);

    // 3. Individual: two drastically different 2x4 halves each with 4 luminance levels
    let mut ind_px = [[0u8; 4]; 16];
    for y in 0..4 {
        for x in 0..4 {
            let base = if x < 2 { [17, 221, 51] } else { [238, 34, 204] };
            let m: i32 = match y {
                0 => 17,
                1 => 5,
                2 => -5,
                _ => -17,
            };
            ind_px[y * 4 + x] = [
                (base[0] + m).clamp(0, 255) as u8,
                (base[1] + m).clamp(0, 255) as u8,
                (base[2] + m).clamp(0, 255) as u8,
                255,
            ];
        }
    }
    let b_ind = Block4x4::from_row_major_rgba(&ind_px);
    let (enc_i, mode_i) = encode_block(&b_ind, &opts);
    assert_eq!(classify_block_mode(&enc_i), mode_i);
    assert_eq!(mode_i, RgbMode::Individual);
    assert!(block_rgb_mse(&b_ind, &decode_block(&enc_i)) < 1.0);

    // 4. T-mode: scattered outlier paint color + 3-color ramp (not separable into 2x4 or 4x2 halves)
    let c1 = [238u8, 17, 17];
    let c2 = [51u8, 136, 204];
    let d = 23i32;
    let t_pal = [
        [c1[0], c1[1], c1[2], 255],
        [
            (i32::from(c2[0]) + d) as u8,
            (i32::from(c2[1]) + d) as u8,
            (i32::from(c2[2]) + d) as u8,
            255,
        ],
        [c2[0], c2[1], c2[2], 255],
        [
            (i32::from(c2[0]) - d) as u8,
            (i32::from(c2[1]) - d) as u8,
            (i32::from(c2[2]) - d) as u8,
            255,
        ],
    ];
    let t_pattern = [0, 1, 2, 3, 2, 0, 3, 1, 3, 2, 0, 1, 1, 3, 2, 0];
    let mut t_px = [[0u8; 4]; 16];
    for i in 0..16 {
        t_px[i] = t_pal[t_pattern[i]];
    }
    let b_t = Block4x4::from_row_major_rgba(&t_px);
    let (enc_t, mode_t) = encode_block(&b_t, &opts);
    assert_eq!(classify_block_mode(&enc_t), mode_t);
    assert_eq!(mode_t, RgbMode::T);
    assert!(block_rgb_mse(&b_t, &decode_block(&enc_t)) < 0.01);

    // 5. H-mode: checkerboard of two distant base colors each at ±d
    let hc1 = [204u8, 51, 34];
    let hc2 = [34u8, 187, 221];
    let hd = 16i32;
    let h_pal = [
        [
            (i32::from(hc1[0]) + hd) as u8,
            (i32::from(hc1[1]) + hd) as u8,
            (i32::from(hc1[2]) + hd) as u8,
            255,
        ],
        [
            (i32::from(hc1[0]) - hd) as u8,
            (i32::from(hc1[1]) - hd) as u8,
            (i32::from(hc1[2]) - hd) as u8,
            255,
        ],
        [
            (i32::from(hc2[0]) + hd) as u8,
            (i32::from(hc2[1]) + hd) as u8,
            (i32::from(hc2[2]) + hd) as u8,
            255,
        ],
        [
            (i32::from(hc2[0]) - hd) as u8,
            (i32::from(hc2[1]) - hd) as u8,
            (i32::from(hc2[2]) - hd) as u8,
            255,
        ],
    ];
    let h_pattern = [0, 2, 1, 3, 2, 0, 3, 1, 1, 3, 0, 2, 3, 1, 2, 0];
    let mut h_px = [[0u8; 4]; 16];
    for i in 0..16 {
        h_px[i] = h_pal[h_pattern[i]];
    }
    let b_h = Block4x4::from_row_major_rgba(&h_px);
    let (enc_h, mode_h) = encode_block(&b_h, &opts);
    assert_eq!(classify_block_mode(&enc_h), mode_h);
    assert_eq!(mode_h, RgbMode::H);
    assert!(block_rgb_mse(&b_h, &decode_block(&enc_h)) < 0.01);
}

#[test]
fn non_multiple_of_four_dimensions_and_edge_clamping() -> TestResult {
    for (w, h) in [(1, 1), (3, 5), (5, 3), (7, 11), (13, 17)] {
        let dims = Dimensions::new(w, h)?;
        let mut rgba = vec![0u8; dims.rgba_byte_len()];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                rgba[off] = ((x * 37 + y * 13) & 255) as u8;
                rgba[off + 1] = ((x * 19 + y * 41) & 255) as u8;
                rgba[off + 2] = ((x * 53 + y * 29) & 255) as u8;
                rgba[off + 3] = if (x + y) % 3 == 0 { 255 } else { 180 };
            }
        }
        let (blocks, stats) = encode_rgba8(&rgba, dims, &EncodeOptions::default())?;
        assert_eq!(blocks.len(), dims.encoded_byte_len());
        assert_eq!(stats.blocks_total, dims.block_count());

        let decoded = decode_rgba8(&blocks, dims)?;
        assert_eq!(decoded.len(), dims.rgba_byte_len());

        // Verify decode_rgba8_into matches decode_rgba8 bit-for-bit.
        let mut decoded_into = vec![0u8; dims.rgba_byte_len()];
        decode_rgba8_into(&blocks, dims, &mut decoded_into)?;
        assert_eq!(decoded, decoded_into);
    }
    Ok(())
}

#[test]
fn parallel_and_sequential_outputs_are_bit_identical() -> TestResult {
    let dims = Dimensions::new(67, 53)?;
    let mut rgba = vec![0u8; dims.rgba_byte_len()];
    for (i, b) in rgba.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(31).wrapping_add(17)) & 255) as u8;
    }

    let (seq_bytes, seq_stats) = encode_rgba8(&rgba, dims, &EncodeOptions::default().with_jobs(1))?;
    let (j2_bytes, j2_stats) = encode_rgba8(&rgba, dims, &EncodeOptions::default().with_jobs(2))?;
    let (j4_bytes, j4_stats) = encode_rgba8(&rgba, dims, &EncodeOptions::default().with_jobs(4))?;
    let (auto_bytes, auto_stats) =
        encode_rgba8(&rgba, dims, &EncodeOptions::default().with_jobs(0))?;

    assert_eq!(seq_bytes, j2_bytes);
    assert_eq!(seq_bytes, j4_bytes);
    assert_eq!(seq_bytes, auto_bytes);
    assert_eq!(seq_stats, j2_stats);
    assert_eq!(seq_stats, j4_stats);
    assert_eq!(seq_stats, auto_stats);
    Ok(())
}

#[test]
fn block_weights_alpha_zero_and_fallback() {
    // Mixed alpha: a == 0 gets weight 0; a == 1 gets weight 1; a == 255 gets weight 255.
    let mut a = [0u8; 16];
    a[0] = 0;
    a[1] = 1;
    a[2] = 128;
    a[3] = 255;
    let blk = Block4x4 {
        r: [0; 16],
        g: [0; 16],
        b: [0; 16],
        a,
    };
    let w_rec = BlockWeights::from_block(&blk, ErrorMetric::Rec709Alpha);
    assert_eq!((w_rec.wr, w_rec.wg, w_rec.wb), (2126, 7152, 722));
    assert_eq!(w_rec.w[0], 0);
    assert_eq!(w_rec.w[1], 1);
    assert_eq!(w_rec.w[2], (128u32 * 128).div_ceil(255) as u8);
    assert_eq!(w_rec.w[3], 255);
    assert!(!w_rec.all_zero_alpha);

    // All alpha == 0 falls back to all-255 and marks all_zero_alpha = true.
    let blk_zero = Block4x4 {
        r: [50; 16],
        g: [60; 16],
        b: [70; 16],
        a: [0; 16],
    };
    let w_fallback = BlockWeights::from_block(&blk_zero, ErrorMetric::Rec709Alpha);
    assert_eq!(w_fallback.w, [255; 16]);
    assert!(w_fallback.uniform);
    assert!(w_fallback.all_zero_alpha);

    // ErrorMetric::Rgb ignores alpha completely.
    let w_rgb = BlockWeights::from_block(&blk, ErrorMetric::Rgb);
    assert_eq!((w_rgb.wr, w_rgb.wg, w_rgb.wb), (1, 1, 1));
    assert_eq!(w_rgb.w, [255; 16]);
    assert!(w_rgb.uniform);
    assert!(!w_rgb.all_zero_alpha);
}

#[test]
fn error_paths_return_clean_errors_without_panicking() -> TestResult {
    assert_eq!(
        Dimensions::new(0, 4),
        Err(EncodeError::InvalidDimensions {
            width: 0,
            height: 4
        })
    );
    assert_eq!(
        Dimensions::new(4, 0),
        Err(EncodeError::InvalidDimensions {
            width: 4,
            height: 0
        })
    );
    assert_eq!(
        Effort::new(101),
        Err(EncodeError::InvalidEffort { effort: 101 })
    );

    let dims = Dimensions::new(8, 8)?;
    let short_rgba = vec![0u8; dims.rgba_byte_len() - 1];
    assert!(matches!(
        encode_rgba8(&short_rgba, dims, &EncodeOptions::default()),
        Err(EncodeError::InputSizeMismatch { .. })
    ));

    let good_rgba = vec![0u8; dims.rgba_byte_len()];
    let mut short_out = vec![0u8; dims.encoded_byte_len() - 1];
    assert!(matches!(
        encode_rgba8_into(&good_rgba, dims, &EncodeOptions::default(), &mut short_out),
        Err(EncodeError::OutputSizeMismatch { .. })
    ));

    let short_blocks = vec![0u8; dims.encoded_byte_len() - 1];
    assert!(matches!(
        decode_rgba8(&short_blocks, dims),
        Err(EncodeError::InputSizeMismatch { .. })
    ));

    // M-1: Dimensions whose byte length exceeds isize::MAX (or overflows usize) must be rejected.
    assert_eq!(
        Dimensions::new(2_000_000_000, 2_000_000_000),
        Err(EncodeError::DimensionsOverflow {
            width: 2_000_000_000,
            height: 2_000_000_000,
        })
    );
    assert_eq!(
        Dimensions::new(u32::MAX, u32::MAX),
        Err(EncodeError::DimensionsOverflow {
            width: u32::MAX,
            height: u32::MAX,
        })
    );

    // M-2: Empty input with huge valid dimensions must reject BEFORE allocating gigabytes.
    let huge_dims = Dimensions::new(100_000, 100_000)?;
    assert_eq!(
        encode_rgba8(&[], huge_dims, &EncodeOptions::default()),
        Err(EncodeError::InputSizeMismatch {
            expected: huge_dims.rgba_byte_len(),
            actual: 0,
        })
    );
    assert_eq!(
        decode_rgba8(&[], huge_dims),
        Err(EncodeError::InputSizeMismatch {
            expected: huge_dims.encoded_byte_len(),
            actual: 0,
        })
    );
    Ok(())
}
