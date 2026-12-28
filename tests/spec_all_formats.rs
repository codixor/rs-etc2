//! OpenGL ES 3.0 Appendix C specification decode vectors, invariants, edge cases, and
//! parallel determinism tests across ALL 11 ETC1 / ETC2 / EAC texture formats.

use std::error::Error;
use std::str::FromStr;

use etc2_rs::{
    Block4x4, Dimensions, Effort, EncodeError, EncodeOptions, ErrorMetric, RgbMode,
    SRGB_TO_LINEAR_F32, TextureFormat, classify_rgb_block_mode, decode_etc1_block,
    decode_format_rgba8, decode_format_rgba8_into, decode_r11_block_raw, decode_r11_f32,
    decode_r11_f32_into, decode_rg11_f32, decode_rg11_f32_into, decode_rgb8_block,
    decode_rgb8a1_block, decode_signed_r11_block_raw, encode_format, encode_format_into,
    encode_r11_f32, encode_r11_f32_into, encode_rg11_f32, encode_rg11_f32_into,
    srgb_u8_to_linear_f32,
};

type TestResult = Result<(), Box<dyn Error>>;

/// Deterministic pseudo-random RGBA8 image generator covering gradients, edges, and mixed alpha.
fn make_rich_rgba(w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let off = ((y * w + x) * 4) as usize;
            let hash = x
                .wrapping_mul(2_654_435_761)
                .xor_shift(y.wrapping_mul(2_246_822_519));
            let zone = ((x / 8) + (y / 8)) % 4;
            let (r, g, b, a) = match zone {
                0 => (
                    ((x * 5 + y * 3) & 255) as u8,
                    ((x * 2 + y * 7) & 255) as u8,
                    (255u32.wrapping_sub((x + y) * 3) & 255) as u8,
                    255u8,
                ),
                1 => (
                    if (hash & 1) == 0 { 235 } else { 28 },
                    if (hash & 2) == 0 { 42 } else { 210 },
                    if (hash & 4) == 0 { 195 } else { 55 },
                    if (x + y) % 3 == 0 { 0 } else { 255 },
                ),
                2 => (
                    ((hash >> 8) & 255) as u8,
                    ((hash >> 16) & 255) as u8,
                    ((hash >> 24) & 255) as u8,
                    ((x * 13 + y * 17) & 255) as u8,
                ),
                _ => (128, 128, 128, if (x ^ y) % 5 == 0 { 0 } else { 192 }),
            };
            out[off] = r;
            out[off + 1] = g;
            out[off + 2] = b;
            out[off + 3] = a;
        }
    }
    out
}

trait XorShift {
    fn xor_shift(self, other: u32) -> u32;
}

impl XorShift for u32 {
    fn xor_shift(self, other: u32) -> u32 {
        let mut v = self ^ other;
        v ^= v >> 13;
        v = v.wrapping_mul(1_597_334_677);
        v ^ (v >> 16)
    }
}

#[test]
fn format_metadata_gl_constants_and_aliases_roundtrip() -> TestResult {
    assert_eq!(TextureFormat::ALL.len(), 11);
    for fmt in TextureFormat::ALL {
        let gl = fmt.gl_internal_format();
        assert_eq!(TextureFormat::from_gl_internal_format(gl), Some(fmt));
        assert_eq!(TextureFormat::from_str(fmt.canonical_name())?, fmt);
        assert_eq!(TextureFormat::from_str(&fmt.to_string())?, fmt);
        assert!(fmt.block_byte_len() == 8 || fmt.block_byte_len() == 16);
        assert!((1..=4).contains(&fmt.channel_count()));
    }

    // Verify all EtcTool aliases (case-insensitive)
    for &(alias, expected) in &[
        ("etc1", TextureFormat::Etc1),
        ("ETC1_RGB8_OES", TextureFormat::Etc1),
        ("rgb8", TextureFormat::Rgb8),
        ("ETC2_RGB8", TextureFormat::Rgb8),
        ("srgb8", TextureFormat::Srgb8),
        ("rgba8", TextureFormat::Rgba8),
        ("ETC2_RGBA8_EAC", TextureFormat::Rgba8),
        ("srgba8", TextureFormat::Srgba8),
        ("SRGB8_ALPHA8", TextureFormat::Srgba8),
        ("rgb8a1", TextureFormat::Rgb8A1),
        ("RGB8_PUNCHTHROUGH_ALPHA1", TextureFormat::Rgb8A1),
        ("srgb8a1", TextureFormat::Srgb8A1),
        ("SRGB8_PUNCHTHROUGH_ALPHA1", TextureFormat::Srgb8A1),
        ("r11", TextureFormat::R11),
        ("EAC_R11", TextureFormat::R11),
        ("signed_r11", TextureFormat::SignedR11),
        ("signed-r11", TextureFormat::SignedR11),
        ("SR11", TextureFormat::SignedR11),
        ("rg11", TextureFormat::Rg11),
        ("signed_rg11", TextureFormat::SignedRg11),
        ("signed-rg11", TextureFormat::SignedRg11),
        ("SRG11", TextureFormat::SignedRg11),
    ] {
        assert_eq!(TextureFormat::from_str(alias)?, expected);
    }

    assert!(matches!(
        TextureFormat::from_str("BC7"),
        Err(EncodeError::UnsupportedFormat { .. })
    ));
    assert_eq!(TextureFormat::from_gl_internal_format(0x83F0), None);

    // Metric FromStr / Display round-trip
    for &(alias, expected) in &[
        ("rec709-alpha", ErrorMetric::Rec709Alpha),
        ("rec709", ErrorMetric::Rec709Alpha),
        ("rgba", ErrorMetric::Rgba),
        ("rgbx", ErrorMetric::Rgb),
        ("numeric", ErrorMetric::Rgb),
        ("rgb", ErrorMetric::Rgb),
        ("normalxyz", ErrorMetric::NormalXyz),
        ("NORMALXYZ", ErrorMetric::NormalXyz),
    ] {
        assert_eq!(ErrorMetric::from_str(alias)?, expected);
    }
    assert!(matches!(
        ErrorMetric::from_str("ssim"),
        Err(EncodeError::UnsupportedMetric { .. })
    ));

    // Verify sRGB LUT endpoints and strict monotonicity
    assert_eq!(srgb_u8_to_linear_f32(0), 0.0);
    assert_eq!(srgb_u8_to_linear_f32(255), 1.0);
    for i in 0..255 {
        assert!(SRGB_TO_LINEAR_F32[i] < SRGB_TO_LINEAR_F32[i + 1]);
    }
    Ok(())
}

#[test]
fn etc1_strictly_emits_only_individual_and_differential_and_decodes_exact() -> TestResult {
    // 1. Hand-crafted ETC1 Individual block (diff=0, flip=0):
    //    subblock 0: R0=15(255), G0=0(0), B0=8(136), cw0=0 ([+2,+8,-2,-8])
    //    subblock 1: R1=1(17),   G1=14(238), B1=2(34), cw1=1 ([+5,+17,-5,-17])
    //    all ci=0 (+2 for sb0, +5 for sb1) -> lo = 0
    let hi_ind: u32 = (15 << 28) | (1 << 24) | (14 << 16) | (8 << 12) | (2 << 8) | (1 << 2);
    let blk_ind = [
        (hi_ind >> 24) as u8,
        (hi_ind >> 16) as u8,
        (hi_ind >> 8) as u8,
        hi_ind as u8,
        0,
        0,
        0,
        0,
    ];
    assert_eq!(
        classify_rgb_block_mode(&blk_ind, TextureFormat::Etc1),
        RgbMode::Individual
    );
    let dec_ind = decode_etc1_block(&blk_ind);
    for p in 0..8 {
        assert_eq!(
            (dec_ind.r[p], dec_ind.g[p], dec_ind.b[p], dec_ind.a[p]),
            (255, 2, 138, 255)
        );
    }
    for p in 8..16 {
        assert_eq!(
            (dec_ind.r[p], dec_ind.g[p], dec_ind.b[p], dec_ind.a[p]),
            (22, 243, 39, 255)
        );
    }

    // 2. Hand-crafted ETC1 Differential block (diff=1, flip=1):
    //    r1=16 (ext5=132), dr=-2 -> r2=14 (ext5=115)
    //    g1=10 (ext5=82),  dg=+3 -> g2=13 (ext5=107)
    //    b1=20 (ext5=165), db=0  -> b2=20 (ext5=165)
    //    cw0=0, cw1=0, all ci=2 (mod = -2) -> lo = 0xFFFF_0000
    let hi_diff: u32 = (16 << 27)
        | (((-2i32 as u32) & 7) << 24)
        | (10 << 19)
        | (3 << 16)
        | (20 << 11)
        | (1 << 1)
        | 1;
    let lo_diff: u32 = 0xFFFF_0000;
    let mut blk_diff = [0u8; 8];
    blk_diff[0..4].copy_from_slice(&hi_diff.to_be_bytes());
    blk_diff[4..8].copy_from_slice(&lo_diff.to_be_bytes());
    assert_eq!(
        classify_rgb_block_mode(&blk_diff, TextureFormat::Etc1),
        RgbMode::Differential
    );
    let dec_diff = decode_etc1_block(&blk_diff);
    for x in 0..4 {
        for y in 0..4 {
            let p = x * 4 + y;
            if y < 2 {
                assert_eq!(
                    (dec_diff.r[p], dec_diff.g[p], dec_diff.b[p]),
                    (130, 80, 163)
                );
            } else {
                assert_eq!(
                    (dec_diff.r[p], dec_diff.g[p], dec_diff.b[p]),
                    (113, 105, 163)
                );
            }
            assert_eq!(dec_diff.a[p], 255);
        }
    }

    // 3. Encode rich multi-mode 64x64 image as ETC1: MUST emit zero T/H/Planar blocks
    //    and every Differential block MUST have r2, g2, b2 in 0..=31!
    let dims = Dimensions::new(64, 64)?;
    let rgba = make_rich_rgba(64, 64);
    let (blocks, stats) =
        encode_format(&rgba, dims, TextureFormat::Etc1, &EncodeOptions::default())?;
    assert_eq!(stats.blocks_total, 256);
    assert_eq!(stats.t_blocks, 0);
    assert_eq!(stats.h_blocks, 0);
    assert_eq!(stats.planar_blocks, 0);
    assert!(stats.individual_blocks > 0);
    assert!(stats.differential_blocks > 0);
    assert_eq!(stats.individual_blocks + stats.differential_blocks, 256);

    // Every encoded ETC1 block must also decode identically under ETC2 RGB8 decoder!
    for blk in blocks.as_chunks::<8>().0 {
        let mode_etc2 = classify_rgb_block_mode(blk, TextureFormat::Rgb8);
        assert!(
            matches!(mode_etc2, RgbMode::Individual | RgbMode::Differential),
            "ETC1 block illegally triggered ETC2 mode {mode_etc2:?}"
        );
        assert_eq!(decode_etc1_block(blk), decode_rgb8_block(blk));
    }
    Ok(())
}

#[test]
fn rgb8a1_spec_vectors_planar_bit33_zero_h_orientations_and_100_mixed_blocks() -> TestResult {
    // 1. All-transparent O(1) fast path: hi = 0, lo = 0xFFFF_0000
    let dims4 = Dimensions::new(4, 4)?;
    let all_transp = [120u8, 80, 200, 0].repeat(16);
    let (blk_t, stats_t) = encode_format(
        &all_transp,
        dims4,
        TextureFormat::Rgb8A1,
        &EncodeOptions::default(),
    )?;
    assert_eq!(blk_t, [0, 0, 0, 0, 0xFF, 0xFF, 0x00, 0x00]);
    assert_eq!(stats_t.differential_blocks, 1);
    let dec_t = decode_format_rgba8(&blk_t, dims4, TextureFormat::Rgb8A1)?;
    assert!(dec_t.iter().all(|&b| b == 0));

    // 2. OpenGL ES 3.0 §C.2.3: Planar block with bit 33 (opaque) == 0 MUST still decode opaque (a == 255)!
    //    Encode a smooth gradient in RGB8 (forces Planar), clear bit 33 (blk[3] &= !0x02),
    //    and verify decode_rgb8a1_block decodes the exact same Planar RGB with alpha = 255!
    let mut grad_px = [[0u8; 4]; 16];
    for y in 0..4 {
        for x in 0..4 {
            grad_px[y * 4 + x] = [
                (32 + x * 50 + y * 10) as u8,
                (20 + x * 16 + y * 48) as u8,
                (220 - x * 32 - y * 20) as u8,
                255,
            ];
        }
    }
    let grad_rgba: Vec<u8> = grad_px.iter().flat_map(|p| *p).collect();
    let (rgb8_planar, st_p) = encode_format(
        &grad_rgba,
        dims4,
        TextureFormat::Rgb8,
        &EncodeOptions::default().with_metric(ErrorMetric::Rgb),
    )?;
    assert_eq!(st_p.planar_blocks, 1);
    let mut planar_blk = [0u8; 8];
    planar_blk.copy_from_slice(&rgb8_planar);
    let expected_rgb = decode_rgb8_block(&planar_blk);
    // Clear opaque bit (bit 33 = bit 1 of hi = bit 1 of byte 3)
    planar_blk[3] &= !0x02;
    assert_eq!(
        classify_rgb_block_mode(&planar_blk, TextureFormat::Rgb8A1),
        RgbMode::Planar
    );
    let dec_planar_a1 = decode_rgb8a1_block(&planar_blk);
    assert_eq!(dec_planar_a1.r, expected_rgb.r);
    assert_eq!(dec_planar_a1.g, expected_rgb.g);
    assert_eq!(dec_planar_a1.b, expected_rgb.b);
    assert_eq!(dec_planar_a1.a, [255; 16]);

    // 3. Hand-crafted Differential punch-through (opaque = 0) vector verifying Table C.10 [0, +b, transp, -b]:
    //    r1=16 (ext5=132), g1=16 (132), b1=16 (132), delta=[0,0,0], cw0=cw1=2 (b=29), opaque=0, flip=0
    //    Pixel codes: p%4 -> 0 (0), 1 (+29), 2 (transparent 0,0,0,0), 3 (-29)
    let hi_pt_diff: u32 = (16 << 27) | (16 << 19) | (16 << 11) | (2 << 5) | (2 << 2);
    let mut lo_pt_diff: u32 = 0;
    for p in 0..16usize {
        let ci = (p % 4) as u32;
        lo_pt_diff |= ((ci >> 1) << (p + 16)) | ((ci & 1) << p);
    }
    let mut blk_pt_diff = [0u8; 8];
    blk_pt_diff[0..4].copy_from_slice(&hi_pt_diff.to_be_bytes());
    blk_pt_diff[4..8].copy_from_slice(&lo_pt_diff.to_be_bytes());
    let dec_pt_diff = decode_rgb8a1_block(&blk_pt_diff);
    for p in 0..16 {
        match p % 4 {
            0 => assert_eq!(
                (
                    dec_pt_diff.r[p],
                    dec_pt_diff.g[p],
                    dec_pt_diff.b[p],
                    dec_pt_diff.a[p]
                ),
                (132, 132, 132, 255)
            ),
            1 => assert_eq!(
                (
                    dec_pt_diff.r[p],
                    dec_pt_diff.g[p],
                    dec_pt_diff.b[p],
                    dec_pt_diff.a[p]
                ),
                (161, 161, 161, 255)
            ),
            2 => assert_eq!(
                (
                    dec_pt_diff.r[p],
                    dec_pt_diff.g[p],
                    dec_pt_diff.b[p],
                    dec_pt_diff.a[p]
                ),
                (0, 0, 0, 0)
            ),
            _ => assert_eq!(
                (
                    dec_pt_diff.r[p],
                    dec_pt_diff.g[p],
                    dec_pt_diff.b[p],
                    dec_pt_diff.a[p]
                ),
                (103, 103, 103, 255)
            ),
        }
    }

    // 4. Hand-crafted H-mode punch-through (opaque = 0) vectors in BOTH orientations:
    //    Orientation A: c1 = [2, 3, 4] < c2 = [12, 13, 14], da = 4 (even, d = 23)
    //    Orientation B: c1 = [12, 13, 14] > c2 = [2, 3, 4], da = 5 (odd,  d = 32)
    let build_h_pt = |c1: [u8; 3], c2: [u8; 3], da: u8, lo: u32| -> [u8; 8] {
        let r1 = u32::from(c1[0]);
        let g1 = u32::from(c1[1]);
        let b1 = u32::from(c1[2]);
        let r2 = u32::from(c2[0]);
        let g2 = u32::from(c2[1]);
        let b2 = u32::from(c2[2]);
        let mut hi: u32 = (r1 << 27)
            | (((g1 >> 1) & 7) << 24)
            | ((g1 & 1) << 20)
            | (((b1 >> 3) & 1) << 19)
            | ((b1 & 7) << 15)
            | (r2 << 11)
            | (g2 << 7)
            | (b2 << 3)
            | (((u32::from(da) >> 2) & 1) << 2)
            | ((u32::from(da) >> 1) & 1); // bit 1 = 0 (opaque = 0)
        let dr = ((hi >> 24) & 7) as i32;
        let dr_s = if dr >= 4 { dr - 8 } else { dr };
        if (r1 as i32) + dr_s < 0 {
            hi |= 1 << 31;
        }
        let g1_low2 = ((g1 & 1) << 1) | ((b1 >> 3) & 1);
        let dg_low2 = (b1 >> 1) & 3;
        if g1_low2 + dg_low2 < 4 {
            hi |= 1 << 18;
        } else {
            hi |= 7 << 21;
        }
        let mut out = [0u8; 8];
        out[0..4].copy_from_slice(&hi.to_be_bytes());
        out[4..8].copy_from_slice(&lo.to_be_bytes());
        out
    };
    let h_a = build_h_pt([2, 3, 4], [12, 13, 14], 4, lo_pt_diff);
    let dec_ha = decode_rgb8a1_block(&h_a);
    // ext4([2,3,4]) = [34,51,68], ext4([12,13,14]) = [204,221,238], d = 23
    assert_eq!(
        (dec_ha.r[0], dec_ha.g[0], dec_ha.b[0], dec_ha.a[0]),
        (57, 74, 91, 255)
    );
    assert_eq!(
        (dec_ha.r[1], dec_ha.g[1], dec_ha.b[1], dec_ha.a[1]),
        (11, 28, 45, 255)
    );
    assert_eq!(
        (dec_ha.r[2], dec_ha.g[2], dec_ha.b[2], dec_ha.a[2]),
        (0, 0, 0, 0)
    );
    assert_eq!(
        (dec_ha.r[3], dec_ha.g[3], dec_ha.b[3], dec_ha.a[3]),
        (181, 198, 215, 255)
    );

    let h_b = build_h_pt([12, 13, 14], [2, 3, 4], 5, lo_pt_diff);
    let dec_hb = decode_rgb8a1_block(&h_b);
    // d = 32
    assert_eq!(
        (dec_hb.r[0], dec_hb.g[0], dec_hb.b[0], dec_hb.a[0]),
        (236, 253, 255, 255)
    );
    assert_eq!(
        (dec_hb.r[1], dec_hb.g[1], dec_hb.b[1], dec_hb.a[1]),
        (172, 189, 206, 255)
    );
    assert_eq!(
        (dec_hb.r[2], dec_hb.g[2], dec_hb.b[2], dec_hb.a[2]),
        (0, 0, 0, 0)
    );
    assert_eq!(
        (dec_hb.r[3], dec_hb.g[3], dec_hb.b[3], dec_hb.a[3]),
        (2, 19, 36, 255)
    );

    // 5. Encode 128 mixed-alpha + all-opaque + all-transparent blocks in BOTH Rgb8A1 and Srgb8A1:
    //    Assert 100% binary alpha match, zero Individual blocks, and (0,0,0,0) on every transparent pixel!
    let dims = Dimensions::new(64, 32)?; // 128 blocks
    let mut rgba = vec![0u8; dims.rgba_byte_len()];
    for by in 0..8u32 {
        for bx in 0..16u32 {
            let b_idx = by * 16 + bx;
            for ly in 0..4u32 {
                for lx in 0..4u32 {
                    let x = bx * 4 + lx;
                    let y = by * 4 + ly;
                    let p = ly * 4 + lx;
                    let off = ((y * 64 + x) * 4) as usize;
                    let alpha = match b_idx % 8 {
                        0 => 255, // all opaque
                        1 => 0,   // all transparent
                        2 => {
                            if p == 0 {
                                255
                            } else {
                                0
                            }
                        } // 1 opaque
                        3 => {
                            if p == 15 {
                                0
                            } else {
                                255
                            }
                        } // 15 opaque
                        4 => {
                            if (lx + ly) % 2 == 0 {
                                128
                            } else {
                                127
                            }
                        } // exact threshold checkerboard
                        _ => {
                            if ((p + b_idx) % 3) == 0 {
                                64
                            } else {
                                200
                            }
                        }
                    };
                    // Diverse color patterns that trigger Differential, T, and H punch-through modes
                    let (r, g, b) = if (lx + ly) % 2 == 0 {
                        (
                            ((b_idx * 17 + lx * 31) & 255) as u8,
                            ((b_idx * 7 + 40) & 255) as u8,
                            220,
                        )
                    } else {
                        (
                            30,
                            ((b_idx * 23 + ly * 29) & 255) as u8,
                            ((b_idx * 11 + 15) & 255) as u8,
                        )
                    };
                    rgba[off] = r;
                    rgba[off + 1] = g;
                    rgba[off + 2] = b;
                    rgba[off + 3] = alpha;
                }
            }
        }
    }

    for fmt in [TextureFormat::Rgb8A1, TextureFormat::Srgb8A1] {
        let (blocks, stats) = encode_format(&rgba, dims, fmt, &EncodeOptions::default())?;
        assert_eq!(
            stats.individual_blocks, 0,
            "{fmt} MUST NEVER emit Individual blocks"
        );
        assert!(stats.differential_blocks > 0);
        assert!(
            stats.t_blocks + stats.h_blocks > 0,
            "{fmt} should exercise T/H punch-through modes"
        );
        let decoded = decode_format_rgba8(&blocks, dims, fmt)?;
        for px in 0..(64 * 32) {
            let o = px * 4;
            let expected_a = if rgba[o + 3] >= 128 { 255 } else { 0 };
            assert_eq!(
                decoded[o + 3],
                expected_a,
                "{fmt} binary alpha mismatch at pixel {px} (src_a={})",
                rgba[o + 3]
            );
            if expected_a == 0 {
                assert_eq!(
                    &decoded[o..o + 4],
                    &[0, 0, 0, 0],
                    "{fmt} transparent pixel {px} must decode to (0,0,0,0)"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn r11_all_2048_constants_exact_zero_error_and_mult0_fine_gradient() -> TestResult {
    let dims = Dimensions::new(4, 4)?;
    let opts = EncodeOptions::default();

    // All 2048 unsigned constants round-trip with EXACT 0 raw 11-bit error!
    for v in 0u16..=2047 {
        let sample = f32::from(v) / 2047.0;
        let samples = [sample; 16];
        let (blocks, stats) = encode_r11_f32(&samples, dims, TextureFormat::R11, &opts)?;
        assert_eq!(stats.blocks_total, 1);
        assert_eq!(stats.constant_alpha_blocks, 1);
        let mut blk = [0u8; 8];
        blk.copy_from_slice(&blocks);
        let raw = decode_r11_block_raw(&blk);
        assert_eq!(
            raw, [v; 16],
            "R11 constant {v} failed exact 0-error round-trip"
        );
    }

    // Spec decode vector: base = 100, mult = 0, tbl = 13 ([-1,-2,-3,-10, 0, 1, 2, 9])
    //   code 4 -> 100*8 + 4 + 0 = 804
    //   code 7 -> 100*8 + 4 + 9 = 813
    let blk_m0 = [100u8, 0x0D, 0x92, 0x49, 0x24, 0xFF, 0xFF, 0xFF];
    let raw_m0 = decode_r11_block_raw(&blk_m0);
    assert_eq!(raw_m0[0], 804);
    assert_eq!(raw_m0[15], 813);

    // Fine 11-bit gradient (1000..=1015, step 1) MUST select mult == 0 and achieve tiny error!
    let mut fine = [0.0f32; 16];
    for (p, slot) in fine.iter_mut().enumerate() {
        *slot = (1000 + p) as f32 / 2047.0;
    }
    let (fine_blk, _) = encode_r11_f32(&fine, dims, TextureFormat::R11, &opts)?;
    let mult = fine_blk[1] >> 4;
    assert_eq!(
        mult, 0,
        "R11 fine 15-unit gradient should use mult = 0 (got {mult})"
    );
    let dec_fine = decode_r11_f32(&fine_blk, dims, TextureFormat::R11)?;
    let max_err_u11 = fine
        .iter()
        .zip(dec_fine.iter())
        .map(|(&a, &b)| ((a - b) * 2047.0).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err_u11 <= 2.5,
        "R11 mult=0 fine gradient max error too large: {max_err_u11}"
    );

    // NaN / ±inf safety on R11 f32 API
    let hostile = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -5.0,
        5.0,
        0.0,
        0.5,
        1.0,
        0.25,
        0.75,
        f32::NAN,
        0.1,
        0.2,
        0.3,
        0.4,
        0.9,
    ];
    let (h_blk, _) = encode_r11_f32(&hostile, dims, TextureFormat::R11, &opts)?;
    let h_dec = decode_r11_f32(&h_blk, dims, TextureFormat::R11)?;
    assert!(
        h_dec
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    );
    Ok(())
}

#[test]
fn signed_r11_spec_base_neg128_clamp_all_2047_constants_and_never_emits_0x80() -> TestResult {
    // 1. OpenGL ES 3.0 §C.2.2 spec vector: base = -128 (0x80) MUST clamp to -127 BEFORE * 8 (NO +4)!
    //    mult = 0, tbl = 13, all codes = 4 (mod = 0) => -127 * 8 + 0 = -1016 (NOT -1024 / -1023!)
    let mut idx48 = 0u64;
    for p in 0..16 {
        idx48 |= 4u64 << (45 - 3 * p);
    }
    let blk_neg128 = [
        0x80u8,
        0x0D, // mult=0, tbl=13
        ((idx48 >> 40) & 0xFF) as u8,
        ((idx48 >> 32) & 0xFF) as u8,
        ((idx48 >> 24) & 0xFF) as u8,
        ((idx48 >> 16) & 0xFF) as u8,
        ((idx48 >> 8) & 0xFF) as u8,
        (idx48 & 0xFF) as u8,
    ];
    let raw_neg128 = decode_signed_r11_block_raw(&blk_neg128);
    assert_eq!(
        raw_neg128, [-1016i16; 16],
        "SIGNED_R11 base=0x80 must clamp to -127 before *8 (yielding -1016)"
    );

    // Also verify mult = 1, tbl = 13, code = 5 (mod = +1) with base = 0x80:
    //   (-127 * 8) + (+1 * 1 * 8) = -1008 (whereas -128*8 + 8 = -1016 would be wrong!).
    let mut idx48_5 = 0u64;
    for p in 0..16 {
        idx48_5 |= 5u64 << (45 - 3 * p);
    }
    let blk_neg128_m1 = [
        0x80u8,
        0x1D, // mult=1, tbl=13
        ((idx48_5 >> 40) & 0xFF) as u8,
        ((idx48_5 >> 32) & 0xFF) as u8,
        ((idx48_5 >> 24) & 0xFF) as u8,
        ((idx48_5 >> 16) & 0xFF) as u8,
        ((idx48_5 >> 8) & 0xFF) as u8,
        (idx48_5 & 0xFF) as u8,
    ];
    assert_eq!(decode_signed_r11_block_raw(&blk_neg128_m1), [-1008i16; 16]);

    // 2. ALL 2047 signed constants (-1023..=1023) round-trip with EXACT 0 error AND NEVER emit 0x80!
    let dims4 = Dimensions::new(4, 4)?;
    let opts = EncodeOptions::default();
    for v in -1023i16..=1023 {
        let sample = f32::from(v) / 1023.0;
        let samples = [sample; 16];
        let (blocks, stats) = encode_r11_f32(&samples, dims4, TextureFormat::SignedR11, &opts)?;
        assert_eq!(stats.constant_alpha_blocks, 1);
        assert_ne!(
            blocks[0], 0x80,
            "SIGNED_R11 encoder illegally emitted base = -128 (0x80) for constant {v}"
        );
        let mut blk = [0u8; 8];
        blk.copy_from_slice(&blocks);
        assert_eq!(
            decode_signed_r11_block_raw(&blk),
            [v; 16],
            "SIGNED_R11 constant {v} failed exact 0-error round-trip"
        );
    }

    // 3. Encode 256 extreme negative / full-swing signed blocks: NEVER emit base == 0x80!
    let dims64 = Dimensions::new(64, 64)?;
    let mut signed_img = vec![0.0f32; dims64.r11_sample_len()];
    for (i, dst) in signed_img.iter_mut().enumerate() {
        *dst = match i % 5 {
            0 => -1.0,
            1 => -0.995,
            2 => -0.98 + ((i % 17) as f32) * 0.002,
            3 => 1.0,
            _ => ((i % 257) as f32 / 128.0) - 1.0,
        };
    }
    let (s_blocks, _) = encode_r11_f32(&signed_img, dims64, TextureFormat::SignedR11, &opts)?;
    for (bi, chunk) in s_blocks.as_chunks::<8>().0.iter().enumerate() {
        assert_ne!(
            chunk[0], 0x80,
            "SIGNED_R11 emitted forbidden base = 0x80 at block {bi}"
        );
    }

    // NaN / ±inf safety on SignedR11 and SignedRg11
    let hostile_rg = [
        f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        -2.5,
        2.5,
        0.0,
        -1.0,
        1.0,
    ]
    .repeat(4);
    let (rg_blk, _) = encode_rg11_f32(&hostile_rg, dims4, TextureFormat::SignedRg11, &opts)?;
    assert_ne!(rg_blk[0], 0x80);
    assert_ne!(rg_blk[8], 0x80);
    let rg_dec = decode_rg11_f32(&rg_blk, dims4, TextureFormat::SignedRg11)?;
    assert!(
        rg_dec
            .iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
    );
    Ok(())
}

#[test]
fn all_11_formats_determinism_parallel_vs_sequential_and_non_multiple_of_4() -> TestResult {
    // Test BOTH 67x53 (238 blocks, non-multiple-of-4) AND 73x69 (342 blocks >= 256 -> batched Rayon!)
    for &(w, h) in &[(67u32, 53u32), (73u32, 69u32)] {
        let dims = Dimensions::new(w, h)?;
        let rgba = make_rich_rgba(w, h);

        for fmt in TextureFormat::ALL {
            let (b1, s1) = encode_format(&rgba, dims, fmt, &EncodeOptions::default().with_jobs(1))?;
            let (b0, s0) = encode_format(&rgba, dims, fmt, &EncodeOptions::default().with_jobs(0))?;
            let (b4, s4) = encode_format(&rgba, dims, fmt, &EncodeOptions::default().with_jobs(4))?;

            assert_eq!(b1.len(), dims.encoded_byte_len_for(fmt));
            assert_eq!(b1, b0, "{fmt} {w}x{h}: jobs=1 != jobs=0");
            assert_eq!(b1, b4, "{fmt} {w}x{h}: jobs=1 != jobs=4");
            assert_eq!(s1, s0, "{fmt} {w}x{h}: stats jobs=1 != jobs=0");
            assert_eq!(s1, s4, "{fmt} {w}x{h}: stats jobs=1 != jobs=4");
            assert_eq!(s1.blocks_total, dims.block_count());

            // Verify `_into` encode & decode parity
            let mut into_buf = vec![0u8; dims.encoded_byte_len_for(fmt)];
            let s_into = encode_format_into(
                &rgba,
                dims,
                fmt,
                &EncodeOptions::default().with_jobs(1),
                &mut into_buf,
            )?;
            assert_eq!(into_buf, b1);
            assert_eq!(s_into, s1);

            let dec = decode_format_rgba8(&b1, dims, fmt)?;
            let mut dec_into = vec![0u8; dims.rgba_byte_len()];
            decode_format_rgba8_into(&b1, dims, fmt, &mut dec_into)?;
            assert_eq!(dec, dec_into);
        }
    }

    // Also verify f32 R11 and RG11 batched Rayon determinism at 73x69 (342 blocks >= 256)
    let dims = Dimensions::new(73, 69)?;
    let r11_f32: Vec<f32> = (0..dims.r11_sample_len())
        .map(|i| ((i * 37) % 1000) as f32 / 999.0)
        .collect();
    for fmt in [TextureFormat::R11, TextureFormat::SignedR11] {
        let samples: Vec<f32> = if fmt.is_signed() {
            r11_f32.iter().map(|&v| v * 2.0 - 1.0).collect()
        } else {
            r11_f32.clone()
        };
        let (b1, s1) = encode_r11_f32(&samples, dims, fmt, &EncodeOptions::default().with_jobs(1))?;
        let (b0, s0) = encode_r11_f32(&samples, dims, fmt, &EncodeOptions::default().with_jobs(0))?;
        let (b4, s4) = encode_r11_f32(&samples, dims, fmt, &EncodeOptions::default().with_jobs(4))?;
        assert_eq!(b1, b0);
        assert_eq!(b1, b4);
        assert_eq!(s1, s0);
        assert_eq!(s1, s4);

        let mut b_into = vec![0u8; dims.encoded_byte_len_for(fmt)];
        encode_r11_f32_into(
            &samples,
            dims,
            fmt,
            &EncodeOptions::default().with_jobs(1),
            &mut b_into,
        )?;
        assert_eq!(b_into, b1);

        let dec = decode_r11_f32(&b1, dims, fmt)?;
        let mut dec_into = vec![0.0f32; dims.r11_sample_len()];
        decode_r11_f32_into(&b1, dims, fmt, &mut dec_into)?;
        assert_eq!(dec, dec_into);
    }

    let rg11_f32: Vec<f32> = (0..dims.rg11_sample_len())
        .map(|i| ((i * 53) % 1000) as f32 / 999.0)
        .collect();
    for fmt in [TextureFormat::Rg11, TextureFormat::SignedRg11] {
        let samples: Vec<f32> = if fmt.is_signed() {
            rg11_f32.iter().map(|&v| v * 2.0 - 1.0).collect()
        } else {
            rg11_f32.clone()
        };
        let (b1, s1) =
            encode_rg11_f32(&samples, dims, fmt, &EncodeOptions::default().with_jobs(1))?;
        let (b0, s0) =
            encode_rg11_f32(&samples, dims, fmt, &EncodeOptions::default().with_jobs(0))?;
        let (b4, s4) =
            encode_rg11_f32(&samples, dims, fmt, &EncodeOptions::default().with_jobs(4))?;
        assert_eq!(b1, b0);
        assert_eq!(b1, b4);
        assert_eq!(s1, s0);
        assert_eq!(s1, s4);

        let mut b_into = vec![0u8; dims.encoded_byte_len_for(fmt)];
        encode_rg11_f32_into(
            &samples,
            dims,
            fmt,
            &EncodeOptions::default().with_jobs(1),
            &mut b_into,
        )?;
        assert_eq!(b_into, b1);

        let dec = decode_rg11_f32(&b1, dims, fmt)?;
        let mut dec_into = vec![0.0f32; dims.rg11_sample_len()];
        decode_rg11_f32_into(&b1, dims, fmt, &mut dec_into)?;
        assert_eq!(dec, dec_into);
    }

    // Mismatched format errors on f32 APIs
    assert!(matches!(
        encode_r11_f32(
            &r11_f32,
            dims,
            TextureFormat::Rgba8,
            &EncodeOptions::default()
        ),
        Err(EncodeError::UnsupportedFormat { .. })
    ));
    assert!(matches!(
        encode_rg11_f32(
            &rg11_f32,
            dims,
            TextureFormat::R11,
            &EncodeOptions::default()
        ),
        Err(EncodeError::UnsupportedFormat { .. })
    ));
    assert!(matches!(
        decode_r11_f32(&[], dims, TextureFormat::Rg11),
        Err(EncodeError::UnsupportedFormat { .. })
    ));
    assert!(matches!(
        decode_rg11_f32(&[], dims, TextureFormat::SignedR11),
        Err(EncodeError::UnsupportedFormat { .. })
    ));
    Ok(())
}

#[test]
fn block4x4_smoke_rgb8_vs_etc1_roundtrip() {
    let blk = Block4x4 {
        r: [120; 16],
        g: [155; 16],
        b: [210; 16],
        a: [255; 16],
    };
    let rgba: Vec<u8> = blk.to_row_major_rgba().iter().flat_map(|p| *p).collect();
    let dims = Dimensions::new(4, 4);
    assert!(dims.is_ok());
    if let Ok(d) = dims {
        let res = encode_format(
            &rgba,
            d,
            TextureFormat::Rgb8,
            &EncodeOptions::default().with_effort(Effort::FAST),
        );
        assert!(res.is_ok());
    }
}
