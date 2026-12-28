//! Spec-exact OpenGL ES 3.0 decoders for all 11 ETC1 / ETC2 / EAC texture formats.

use crate::block::{Block4x4, Dimensions};
use crate::eac::EAC_MOD;
use crate::error::EncodeError;
use crate::etc2_rgb::{
    ETC1_MOD, ETC2_DIST, ETC2_PUNCHTHROUGH_MOD, ext4, ext5, ext6, ext7, sign_extend_3,
};
use crate::format::TextureFormat;
use crate::{CancelCheck, NeverCancel};

// ============================================================================
// Symmetric NaN-Safe 11-Bit Conversion Helpers
// ============================================================================

/// Converts a normalized `[0.0, 1.0]` `f32` into an unsigned 11-bit integer in `0..=2047`.
///
/// Maps `NaN` and `-inf` to `0`, and `+inf` to `2047`.
#[inline]
pub(crate) fn f32_to_u11(v: f32) -> i32 {
    if !v.is_finite() {
        return if v.is_infinite() && v.is_sign_positive() {
            2047
        } else {
            0
        };
    }
    (v.clamp(0.0, 1.0) * 2047.0).round() as i32
}

/// Converts an unsigned 11-bit integer (`0..=2047`) into normalized `f32` in `[0.0, 1.0]`.
#[inline]
pub(crate) fn u11_to_f32(v: u16) -> f32 {
    f32::from(v.min(2047)) / 2047.0
}

/// Converts a signed normalized `[-1.0, 1.0]` `f32` into a signed 11-bit integer in `-1023..=1023`.
///
/// Maps `NaN` to `0`, `-inf` to `-1023`, and `+inf` to `+1023`.
#[inline]
pub(crate) fn f32_to_i11(v: f32) -> i32 {
    if !v.is_finite() {
        return if v.is_nan() {
            0
        } else if v.is_sign_positive() {
            1023
        } else {
            -1023
        };
    }
    (v.clamp(-1.0, 1.0) * 1023.0).round() as i32
}

/// Converts a signed 11-bit integer (`-1023..=1023`) into normalized `f32` in `[-1.0, 1.0]`.
#[inline]
pub(crate) fn i11_to_f32(v: i16) -> f32 {
    f32::from(v.clamp(-1023, 1023)) / 1023.0
}

/// Converts an 8-bit unsigned sample (`0..=255`) into an unsigned 11-bit integer (`0..=2047`).
#[inline]
pub(crate) const fn u8_to_u11(v: u8) -> i32 {
    (v as i32 * 2047 + 127) / 255
}

/// Converts an unsigned 11-bit integer (`0..=2047`) into an 8-bit unsigned sample (`0..=255`).
#[inline]
pub(crate) const fn u11_to_u8(v: u16) -> u8 {
    let clamped = if v > 2047 { 2047u32 } else { v as u32 };
    ((clamped * 255 + 1023) / 2047) as u8
}

/// Converts an 8-bit unsigned sample (`0..=255`, representing `[-1.0, 1.0]`) into a signed
/// 11-bit integer (`-1023..=1023`).
#[inline]
pub(crate) const fn u8_to_i11(v: u8) -> i32 {
    let num = (v as i32 * 2 - 255) * 1023;
    if num >= 0 {
        (num + 127) / 255
    } else {
        (num - 127) / 255
    }
}

/// Converts a signed 11-bit integer (`-1023..=1023`) into an 8-bit unsigned sample (`0..=255`).
#[inline]
pub(crate) const fn i11_to_u8(v: i16) -> u8 {
    let clamped = if v < -1023 {
        -1023i32
    } else if v > 1023 {
        1023i32
    } else {
        v as i32
    };
    let shifted = clamped + 1023; // 0..=2046
    ((shifted * 255 + 1023) / 2046) as u8
}

// ============================================================================
// Internal Shared RGB / EAC Block Helpers
// ============================================================================

#[inline]
fn unpack_idx48(blk: [u8; 8]) -> u64 {
    (u64::from(blk[2]) << 40)
        | (u64::from(blk[3]) << 32)
        | (u64::from(blk[4]) << 24)
        | (u64::from(blk[5]) << 16)
        | (u64::from(blk[6]) << 8)
        | u64::from(blk[7])
}

#[inline]
fn decode_eac_alpha8(blk: [u8; 8]) -> [u8; 16] {
    let mut a = [0u8; 16];
    let base = i32::from(blk[0]);
    let mult = i32::from(blk[1] >> 4);
    let tbl = usize::from(blk[1] & 0xF);
    let idx48 = unpack_idx48(blk);

    for (p, dst) in a.iter_mut().enumerate() {
        let code = ((idx48 >> (45 - 3 * p)) & 7) as usize;
        let val = (base + EAC_MOD[tbl][code] * mult).clamp(0, 255);
        *dst = val as u8;
    }
    a
}

#[inline]
fn decode_planar_rgb(hi: u32, lo: u32) -> ([u8; 16], [u8; 16], [u8; 16]) {
    let mut r = [0u8; 16];
    let mut g = [0u8; 16];
    let mut b = [0u8; 16];

    let ro = i32::from(ext6(((hi >> 25) & 63) as u8));
    let go = i32::from(ext7(((((hi >> 24) & 1) << 6) | ((hi >> 17) & 63)) as u8));
    let bo = i32::from(ext6(
        ((((hi >> 16) & 1) << 5) | (((hi >> 11) & 3) << 3) | ((hi >> 7) & 7)) as u8,
    ));
    let rh = i32::from(ext6(((((hi >> 2) & 31) << 1) | (hi & 1)) as u8));
    let gh = i32::from(ext7(((lo >> 25) & 127) as u8));
    let bh = i32::from(ext6(((lo >> 19) & 63) as u8));
    let rv = i32::from(ext6(((lo >> 13) & 63) as u8));
    let gv = i32::from(ext7(((lo >> 6) & 127) as u8));
    let bv = i32::from(ext6((lo & 63) as u8));

    for x in 0..4i32 {
        for y in 0..4i32 {
            let p = (x as usize) * 4 + (y as usize);
            let rr = (x * (rh - ro) + y * (rv - ro) + 4 * ro + 2) >> 2;
            let gg = (x * (gh - go) + y * (gv - go) + 4 * go + 2) >> 2;
            let bb = (x * (bh - bo) + y * (bv - bo) + 4 * bo + 2) >> 2;
            r[p] = rr.clamp(0, 255) as u8;
            g[p] = gg.clamp(0, 255) as u8;
            b[p] = bb.clamp(0, 255) as u8;
        }
    }
    (r, g, b)
}

#[inline]
fn decode_t_palette(hi: u32) -> [[u8; 3]; 4] {
    let tr1 = ((((hi >> 27) & 3) << 2) | ((hi >> 24) & 3)) as u8;
    let tg1 = ((hi >> 20) & 15) as u8;
    let tb1 = ((hi >> 16) & 15) as u8;
    let tr2 = ((hi >> 12) & 15) as u8;
    let tg2 = ((hi >> 8) & 15) as u8;
    let tb2 = ((hi >> 4) & 15) as u8;
    let da = ((((hi >> 2) & 3) << 1) | (hi & 1)) as usize;
    let d = ETC2_DIST[da];

    let c1r = i32::from(ext4(tr1));
    let c1g = i32::from(ext4(tg1));
    let c1b = i32::from(ext4(tb1));
    let c2r = i32::from(ext4(tr2));
    let c2g = i32::from(ext4(tg2));
    let c2b = i32::from(ext4(tb2));

    [
        [c1r as u8, c1g as u8, c1b as u8],
        [
            (c2r + d).min(255) as u8,
            (c2g + d).min(255) as u8,
            (c2b + d).min(255) as u8,
        ],
        [c2r as u8, c2g as u8, c2b as u8],
        [
            (c2r - d).max(0) as u8,
            (c2g - d).max(0) as u8,
            (c2b - d).max(0) as u8,
        ],
    ]
}

#[inline]
fn decode_h_palette(hi: u32) -> [[u8; 3]; 4] {
    let hr1 = ((hi >> 27) & 15) as u8;
    let hg1 = ((((hi >> 24) & 7) << 1) | ((hi >> 20) & 1)) as u8;
    let hb1 = ((((hi >> 19) & 1) << 3) | ((hi >> 15) & 7)) as u8;
    let hr2 = ((hi >> 11) & 15) as u8;
    let hg2 = ((hi >> 7) & 15) as u8;
    let hb2 = ((hi >> 3) & 15) as u8;

    let c1 = (u16::from(hr1) << 8) | (u16::from(hg1) << 4) | u16::from(hb1);
    let c2 = (u16::from(hr2) << 8) | (u16::from(hg2) << 4) | u16::from(hb2);
    let da = ((((hi >> 2) & 1) << 2) | ((hi & 1) << 1) | u32::from(c1 >= c2)) as usize;
    let d = ETC2_DIST[da];

    let c1r = i32::from(ext4(hr1));
    let c1g = i32::from(ext4(hg1));
    let c1b = i32::from(ext4(hb1));
    let c2r = i32::from(ext4(hr2));
    let c2g = i32::from(ext4(hg2));
    let c2b = i32::from(ext4(hb2));

    [
        [
            (c1r + d).min(255) as u8,
            (c1g + d).min(255) as u8,
            (c1b + d).min(255) as u8,
        ],
        [
            (c1r - d).max(0) as u8,
            (c1g - d).max(0) as u8,
            (c1b - d).max(0) as u8,
        ],
        [
            (c2r + d).min(255) as u8,
            (c2g + d).min(255) as u8,
            (c2b + d).min(255) as u8,
        ],
        [
            (c2r - d).max(0) as u8,
            (c2g - d).max(0) as u8,
            (c2b - d).max(0) as u8,
        ],
    ]
}

// ============================================================================
// Public Block-Level Decoders (All 11 Formats)
// ============================================================================

/// Decodes an 8-byte `GL_ETC1_RGB8_OES` block (Individual + Differential only) into a
/// column-major [`Block4x4`] with `a = [255; 16]`.
#[must_use]
pub fn decode_etc1_block(blk: &[u8; 8]) -> Block4x4 {
    let mut r = [0u8; 16];
    let mut g = [0u8; 16];
    let mut b = [0u8; 16];

    let hi = u32::from_be_bytes([blk[0], blk[1], blk[2], blk[3]]);
    let lo = u32::from_be_bytes([blk[4], blk[5], blk[6], blk[7]]);
    let diff = (hi >> 1) & 1;
    let flip = (hi & 1) != 0;

    let bases = if diff != 0 {
        let r1 = ((hi >> 27) & 31) as i32;
        let dr = sign_extend_3((hi >> 24) & 7);
        let g1 = ((hi >> 19) & 31) as i32;
        let dg = sign_extend_3((hi >> 16) & 7);
        let b1 = ((hi >> 11) & 31) as i32;
        let db = sign_extend_3((hi >> 8) & 7);

        let r2 = (r1 + dr).clamp(0, 31) as u8;
        let g2 = (g1 + dg).clamp(0, 31) as u8;
        let b2 = (b1 + db).clamp(0, 31) as u8;
        [
            [
                i32::from(ext5(r1 as u8)),
                i32::from(ext5(g1 as u8)),
                i32::from(ext5(b1 as u8)),
            ],
            [
                i32::from(ext5(r2)),
                i32::from(ext5(g2)),
                i32::from(ext5(b2)),
            ],
        ]
    } else {
        [
            [
                i32::from(ext4(((hi >> 28) & 15) as u8)),
                i32::from(ext4(((hi >> 20) & 15) as u8)),
                i32::from(ext4(((hi >> 12) & 15) as u8)),
            ],
            [
                i32::from(ext4(((hi >> 24) & 15) as u8)),
                i32::from(ext4(((hi >> 16) & 15) as u8)),
                i32::from(ext4(((hi >> 8) & 15) as u8)),
            ],
        ]
    };

    let cws = [((hi >> 5) & 7) as usize, ((hi >> 2) & 7) as usize];
    for p in 0..16 {
        let x = p >> 2;
        let y = p & 3;
        let sb = usize::from(if flip { y >= 2 } else { x >= 2 });
        let ci = ((((lo >> (p + 16)) & 1) << 1) | ((lo >> p) & 1)) as usize;
        let m = ETC1_MOD[cws[sb]][ci];
        r[p] = (bases[sb][0] + m).clamp(0, 255) as u8;
        g[p] = (bases[sb][1] + m).clamp(0, 255) as u8;
        b[p] = (bases[sb][2] + m).clamp(0, 255) as u8;
    }

    Block4x4 {
        r,
        g,
        b,
        a: [255; 16],
    }
}

/// Decodes an 8-byte `GL_COMPRESSED_RGB8_ETC2` / `GL_COMPRESSED_SRGB8_ETC2` block (all 5 modes)
/// into a column-major [`Block4x4`] with `a = [255; 16]`.
#[must_use]
pub fn decode_rgb8_block(blk: &[u8; 8]) -> Block4x4 {
    let mut r = [0u8; 16];
    let mut g = [0u8; 16];
    let mut b = [0u8; 16];

    let hi = u32::from_be_bytes([blk[0], blk[1], blk[2], blk[3]]);
    let lo = u32::from_be_bytes([blk[4], blk[5], blk[6], blk[7]]);
    let diff = (hi >> 1) & 1;
    let flip = (hi & 1) != 0;

    if diff != 0 {
        let r1 = ((hi >> 27) & 31) as i32;
        let dr = sign_extend_3((hi >> 24) & 7);
        let g1 = ((hi >> 19) & 31) as i32;
        let dg = sign_extend_3((hi >> 16) & 7);
        let b1 = ((hi >> 11) & 31) as i32;
        let db = sign_extend_3((hi >> 8) & 7);

        let r2 = r1 + dr;
        let g2 = g1 + dg;
        let b2 = b1 + db;

        if !(0..=31).contains(&r2) {
            let pal = decode_t_palette(hi);
            for p in 0..16 {
                let ci = ((((lo >> (p + 16)) & 1) << 1) | ((lo >> p) & 1)) as usize;
                r[p] = pal[ci][0];
                g[p] = pal[ci][1];
                b[p] = pal[ci][2];
            }
        } else if !(0..=31).contains(&g2) {
            let pal = decode_h_palette(hi);
            for p in 0..16 {
                let ci = ((((lo >> (p + 16)) & 1) << 1) | ((lo >> p) & 1)) as usize;
                r[p] = pal[ci][0];
                g[p] = pal[ci][1];
                b[p] = pal[ci][2];
            }
        } else if !(0..=31).contains(&b2) {
            let (pr, pg, pb) = decode_planar_rgb(hi, lo);
            r = pr;
            g = pg;
            b = pb;
        } else {
            let bases = [
                [
                    i32::from(ext5(r1 as u8)),
                    i32::from(ext5(g1 as u8)),
                    i32::from(ext5(b1 as u8)),
                ],
                [
                    i32::from(ext5(r2 as u8)),
                    i32::from(ext5(g2 as u8)),
                    i32::from(ext5(b2 as u8)),
                ],
            ];
            let cws = [((hi >> 5) & 7) as usize, ((hi >> 2) & 7) as usize];
            for p in 0..16 {
                let x = p >> 2;
                let y = p & 3;
                let sb = usize::from(if flip { y >= 2 } else { x >= 2 });
                let ci = ((((lo >> (p + 16)) & 1) << 1) | ((lo >> p) & 1)) as usize;
                let m = ETC1_MOD[cws[sb]][ci];
                r[p] = (bases[sb][0] + m).clamp(0, 255) as u8;
                g[p] = (bases[sb][1] + m).clamp(0, 255) as u8;
                b[p] = (bases[sb][2] + m).clamp(0, 255) as u8;
            }
        }
    } else {
        let bases = [
            [
                i32::from(ext4(((hi >> 28) & 15) as u8)),
                i32::from(ext4(((hi >> 20) & 15) as u8)),
                i32::from(ext4(((hi >> 12) & 15) as u8)),
            ],
            [
                i32::from(ext4(((hi >> 24) & 15) as u8)),
                i32::from(ext4(((hi >> 16) & 15) as u8)),
                i32::from(ext4(((hi >> 8) & 15) as u8)),
            ],
        ];
        let cws = [((hi >> 5) & 7) as usize, ((hi >> 2) & 7) as usize];
        for p in 0..16 {
            let x = p >> 2;
            let y = p & 3;
            let sb = usize::from(if flip { y >= 2 } else { x >= 2 });
            let ci = ((((lo >> (p + 16)) & 1) << 1) | ((lo >> p) & 1)) as usize;
            let m = ETC1_MOD[cws[sb]][ci];
            r[p] = (bases[sb][0] + m).clamp(0, 255) as u8;
            g[p] = (bases[sb][1] + m).clamp(0, 255) as u8;
            b[p] = (bases[sb][2] + m).clamp(0, 255) as u8;
        }
    }

    Block4x4 {
        r,
        g,
        b,
        a: [255; 16],
    }
}

/// Decodes an 8-byte `GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2` /
/// `GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2` block strictly per OpenGL ES 3.0 §C.2.3.
///
/// - Individual mode does not exist; overflow detection into T, H, and Planar runs regardless of
///   the `opaque` bit (bit 33).
/// - Planar mode ignores `opaque = 0` and always decodes all 16 pixels as opaque (`alpha = 255`).
/// - Differential, T, and H modes decode `ci = 2` as transparent black `(0, 0, 0, 0)` when
///   `opaque = 0`, and Differential uses Table C.10 (`[0, +b, 0, -b]`).
#[must_use]
pub fn decode_rgb8a1_block(blk: &[u8; 8]) -> Block4x4 {
    let mut r = [0u8; 16];
    let mut g = [0u8; 16];
    let mut b = [0u8; 16];
    let mut a = [255u8; 16];

    let hi = u32::from_be_bytes([blk[0], blk[1], blk[2], blk[3]]);
    let lo = u32::from_be_bytes([blk[4], blk[5], blk[6], blk[7]]);
    let opaque = ((hi >> 1) & 1) != 0;
    let flip = (hi & 1) != 0;

    let r1 = ((hi >> 27) & 31) as i32;
    let dr = sign_extend_3((hi >> 24) & 7);
    let g1 = ((hi >> 19) & 31) as i32;
    let dg = sign_extend_3((hi >> 16) & 7);
    let b1 = ((hi >> 11) & 31) as i32;
    let db = sign_extend_3((hi >> 8) & 7);

    let r2 = r1 + dr;
    let g2 = g1 + dg;
    let b2 = b1 + db;

    if !(0..=31).contains(&r2) {
        let pal = decode_t_palette(hi);
        for p in 0..16 {
            let ci = ((((lo >> (p + 16)) & 1) << 1) | ((lo >> p) & 1)) as usize;
            if !opaque && ci == 2 {
                r[p] = 0;
                g[p] = 0;
                b[p] = 0;
                a[p] = 0;
            } else {
                r[p] = pal[ci][0];
                g[p] = pal[ci][1];
                b[p] = pal[ci][2];
                a[p] = 255;
            }
        }
    } else if !(0..=31).contains(&g2) {
        let pal = decode_h_palette(hi);
        for p in 0..16 {
            let ci = ((((lo >> (p + 16)) & 1) << 1) | ((lo >> p) & 1)) as usize;
            if !opaque && ci == 2 {
                r[p] = 0;
                g[p] = 0;
                b[p] = 0;
                a[p] = 0;
            } else {
                r[p] = pal[ci][0];
                g[p] = pal[ci][1];
                b[p] = pal[ci][2];
                a[p] = 255;
            }
        }
    } else if !(0..=31).contains(&b2) {
        // OpenGL ES 3.0 §C.2.3: Planar mode ignores opaque = 0 and decodes all 16 pixels opaque.
        let (pr, pg, pb) = decode_planar_rgb(hi, lo);
        r = pr;
        g = pg;
        b = pb;
    } else {
        let bases = [
            [
                i32::from(ext5(r1 as u8)),
                i32::from(ext5(g1 as u8)),
                i32::from(ext5(b1 as u8)),
            ],
            [
                i32::from(ext5(r2 as u8)),
                i32::from(ext5(g2 as u8)),
                i32::from(ext5(b2 as u8)),
            ],
        ];
        let cws = [((hi >> 5) & 7) as usize, ((hi >> 2) & 7) as usize];
        for p in 0..16 {
            let x = p >> 2;
            let y = p & 3;
            let sb = usize::from(if flip { y >= 2 } else { x >= 2 });
            let ci = ((((lo >> (p + 16)) & 1) << 1) | ((lo >> p) & 1)) as usize;
            if !opaque && ci == 2 {
                r[p] = 0;
                g[p] = 0;
                b[p] = 0;
                a[p] = 0;
            } else {
                let m = if opaque {
                    ETC1_MOD[cws[sb]][ci]
                } else {
                    ETC2_PUNCHTHROUGH_MOD[cws[sb]][ci]
                };
                r[p] = (bases[sb][0] + m).clamp(0, 255) as u8;
                g[p] = (bases[sb][1] + m).clamp(0, 255) as u8;
                b[p] = (bases[sb][2] + m).clamp(0, 255) as u8;
                a[p] = 255;
            }
        }
    }

    Block4x4 { r, g, b, a }
}

/// Decodes a single 16-byte `ETC2_RGBA8_EAC` / `ETC2_SRGB8_ALPHA8_EAC` block into a
/// column-major [`Block4x4`].
#[must_use]
pub fn decode_block(blk: &[u8; 16]) -> Block4x4 {
    let eac = [
        blk[0], blk[1], blk[2], blk[3], blk[4], blk[5], blk[6], blk[7],
    ];
    let rgb = [
        blk[8], blk[9], blk[10], blk[11], blk[12], blk[13], blk[14], blk[15],
    ];
    let mut out = decode_rgb8_block(&rgb);
    out.a = decode_eac_alpha8(eac);
    out
}

/// Decodes an 8-byte unsigned `GL_COMPRESSED_R11_EAC` block into 16 column-major raw 11-bit
/// unsigned integers in `0..=2047` per OpenGL ES 3.0 §C.2.1.
#[must_use]
pub fn decode_r11_block_raw(blk: &[u8; 8]) -> [u16; 16] {
    let mut out = [0u16; 16];
    let base = i32::from(blk[0]);
    let mult = i32::from(blk[1] >> 4);
    let tbl = usize::from(blk[1] & 0xF);
    let step = if mult == 0 { 1 } else { mult * 8 };
    let center = base * 8 + 4;
    let idx48 = unpack_idx48(*blk);

    for (p, dst) in out.iter_mut().enumerate() {
        let code = ((idx48 >> (45 - 3 * p)) & 7) as usize;
        let val = (center + EAC_MOD[tbl][code] * step).clamp(0, 2047);
        *dst = val as u16;
    }
    out
}

/// Decodes an 8-byte signed `GL_COMPRESSED_SIGNED_R11_EAC` block into 16 column-major raw 11-bit
/// signed integers in `-1023..=1023` per OpenGL ES 3.0 §C.2.2.
///
/// Enforces the spec rule clamping `base_codeword == -128` (`0x80`) to `-127` BEFORE multiplying
/// by 8 (with no `+4` offset).
#[must_use]
pub fn decode_signed_r11_block_raw(blk: &[u8; 8]) -> [i16; 16] {
    let mut out = [0i16; 16];
    let base = i32::from((blk[0] as i8).max(-127));
    let mult = i32::from(blk[1] >> 4);
    let tbl = usize::from(blk[1] & 0xF);
    let step = if mult == 0 { 1 } else { mult * 8 };
    let center = base * 8;
    let idx48 = unpack_idx48(*blk);

    for (p, dst) in out.iter_mut().enumerate() {
        let code = ((idx48 >> (45 - 3 * p)) & 7) as usize;
        let val = (center + EAC_MOD[tbl][code] * step).clamp(-1023, 1023);
        *dst = val as i16;
    }
    out
}

// ============================================================================
// Public Image-Level Decoders
// ============================================================================

/// Decodes raw mip-0 blocks in any of the 11 [`TextureFormat`]s into a caller-provided tightly
/// packed RGBA8 buffer (`width * height * 4`).
///
/// Channel expansion follows OpenGL swizzle rules:
/// - `Etc1` / `Rgb8` / `Srgb8`: `(R, G, B, 255)`.
/// - `Rgba8` / `Srgba8` / `Rgb8A1` / `Srgb8A1`: `(R, G, B, A)`.
/// - `R11` / `SignedR11`: `(R8, 0, 0, 255)`.
/// - `Rg11` / `SignedRg11`: `(R8, G8, 0, 255)`.
///
/// # Errors
/// Returns [`EncodeError::InputSizeMismatch`] or [`EncodeError::OutputSizeMismatch`].
pub(crate) fn decode_format_rgba8_into_cancellable<C: CancelCheck>(
    blocks: &[u8],
    dims: Dimensions,
    format: TextureFormat,
    out: &mut [u8],
    cancel: &C,
) -> Result<(), EncodeError> {
    let expected_blocks = dims.encoded_byte_len_for(format);
    if blocks.len() != expected_blocks {
        return Err(EncodeError::InputSizeMismatch {
            expected: expected_blocks,
            actual: blocks.len(),
        });
    }
    if out.len() != dims.rgba_byte_len() {
        return Err(EncodeError::OutputSizeMismatch {
            expected: dims.rgba_byte_len(),
            actual: out.len(),
        });
    }

    let w = dims.width() as usize;
    let h = dims.height() as usize;
    let bw = dims.blocks_x() as usize;
    let bh = dims.blocks_y() as usize;
    let stride = w * 4;
    let bpb = format.block_byte_len();

    for by in 0..bh {
        if cancel.is_cancelled() {
            return Err(EncodeError::TaskCancelled);
        }
        let y0 = by * 4;
        let y_max = (h - y0).min(4);
        for bx in 0..bw {
            let x0 = bx * 4;
            let x_max = (w - x0).min(4);
            let off = (by * bw + bx) * bpb;
            let src = &blocks[off..off + bpb];

            let decoded = match format {
                TextureFormat::Rgba8 | TextureFormat::Srgba8 => {
                    let mut blk = [0u8; 16];
                    blk.copy_from_slice(src);
                    decode_block(&blk)
                }
                TextureFormat::Etc1 => {
                    let mut blk = [0u8; 8];
                    blk.copy_from_slice(src);
                    decode_etc1_block(&blk)
                }
                TextureFormat::Rgb8 | TextureFormat::Srgb8 => {
                    let mut blk = [0u8; 8];
                    blk.copy_from_slice(src);
                    decode_rgb8_block(&blk)
                }
                TextureFormat::Rgb8A1 | TextureFormat::Srgb8A1 => {
                    let mut blk = [0u8; 8];
                    blk.copy_from_slice(src);
                    decode_rgb8a1_block(&blk)
                }
                TextureFormat::R11 => {
                    let mut blk = [0u8; 8];
                    blk.copy_from_slice(src);
                    let raw = decode_r11_block_raw(&blk);
                    let mut r = [0u8; 16];
                    for p in 0..16 {
                        r[p] = u11_to_u8(raw[p]);
                    }
                    Block4x4 {
                        r,
                        g: [0; 16],
                        b: [0; 16],
                        a: [255; 16],
                    }
                }
                TextureFormat::SignedR11 => {
                    let mut blk = [0u8; 8];
                    blk.copy_from_slice(src);
                    let raw = decode_signed_r11_block_raw(&blk);
                    let mut r = [0u8; 16];
                    for p in 0..16 {
                        r[p] = i11_to_u8(raw[p]);
                    }
                    Block4x4 {
                        r,
                        g: [0; 16],
                        b: [0; 16],
                        a: [255; 16],
                    }
                }
                TextureFormat::Rg11 => {
                    let mut blk_r = [0u8; 8];
                    let mut blk_g = [0u8; 8];
                    blk_r.copy_from_slice(&src[0..8]);
                    blk_g.copy_from_slice(&src[8..16]);
                    let raw_r = decode_r11_block_raw(&blk_r);
                    let raw_g = decode_r11_block_raw(&blk_g);
                    let mut r = [0u8; 16];
                    let mut g = [0u8; 16];
                    for p in 0..16 {
                        r[p] = u11_to_u8(raw_r[p]);
                        g[p] = u11_to_u8(raw_g[p]);
                    }
                    Block4x4 {
                        r,
                        g,
                        b: [0; 16],
                        a: [255; 16],
                    }
                }
                TextureFormat::SignedRg11 => {
                    let mut blk_r = [0u8; 8];
                    let mut blk_g = [0u8; 8];
                    blk_r.copy_from_slice(&src[0..8]);
                    blk_g.copy_from_slice(&src[8..16]);
                    let raw_r = decode_signed_r11_block_raw(&blk_r);
                    let raw_g = decode_signed_r11_block_raw(&blk_g);
                    let mut r = [0u8; 16];
                    let mut g = [0u8; 16];
                    for p in 0..16 {
                        r[p] = i11_to_u8(raw_r[p]);
                        g[p] = i11_to_u8(raw_g[p]);
                    }
                    Block4x4 {
                        r,
                        g,
                        b: [0; 16],
                        a: [255; 16],
                    }
                }
            };

            for y in 0..y_max {
                let row_off = (y0 + y) * stride;
                for x in 0..x_max {
                    let p = x * 4 + y;
                    let dst = row_off + (x0 + x) * 4;
                    out[dst] = decoded.r[p];
                    out[dst + 1] = decoded.g[p];
                    out[dst + 2] = decoded.b[p];
                    out[dst + 3] = decoded.a[p];
                }
            }
        }
    }

    if cancel.is_cancelled() {
        return Err(EncodeError::TaskCancelled);
    }

    Ok(())
}

/// Decodes raw mip-0 blocks in any of the 11 [`TextureFormat`]s into a caller-provided tightly
/// packed RGBA8 buffer (`width * height * 4`).
///
/// Channel expansion follows OpenGL swizzle rules:
/// - `Etc1` / `Rgb8` / `Srgb8`: `(R, G, B, 255)`.
/// - `Rgba8` / `Srgba8` / `Rgb8A1` / `Srgb8A1`: `(R, G, B, A)`.
/// - `R11` / `SignedR11`: `(R8, 0, 0, 255)`.
/// - `Rg11` / `SignedRg11`: `(R8, G8, 0, 255)`.
///
/// # Errors
/// Returns [`EncodeError::InputSizeMismatch`] or [`EncodeError::OutputSizeMismatch`].
pub fn decode_format_rgba8_into(
    blocks: &[u8],
    dims: Dimensions,
    format: TextureFormat,
    out: &mut [u8],
) -> Result<(), EncodeError> {
    decode_format_rgba8_into_cancellable(blocks, dims, format, out, &NeverCancel)
}

/// Decodes raw mip-0 blocks in any of the 11 [`TextureFormat`]s into a newly allocated tightly
/// packed RGBA8 buffer (`width * height * 4`).
///
/// Validates `blocks.len() == dims.encoded_byte_len_for(format)` before allocating.
///
/// # Errors
/// Returns [`EncodeError::InputSizeMismatch`] if `blocks.len()` does not match `dims` and `format`.
pub fn decode_format_rgba8(
    blocks: &[u8],
    dims: Dimensions,
    format: TextureFormat,
) -> Result<Vec<u8>, EncodeError> {
    let expected = dims.encoded_byte_len_for(format);
    if blocks.len() != expected {
        return Err(EncodeError::InputSizeMismatch {
            expected,
            actual: blocks.len(),
        });
    }
    let mut out = vec![0u8; dims.rgba_byte_len()];
    decode_format_rgba8_into(blocks, dims, format, &mut out)?;
    Ok(out)
}

/// Decodes raw `ETC2_RGBA8_EAC` mip-0 blocks into a caller-provided tightly packed RGBA8 buffer.
///
/// # Errors
/// Returns [`EncodeError::InputSizeMismatch`] or [`EncodeError::OutputSizeMismatch`] if either
/// slice does not match `dims`.
pub fn decode_rgba8_into(
    blocks: &[u8],
    dims: Dimensions,
    out: &mut [u8],
) -> Result<(), EncodeError> {
    decode_format_rgba8_into(blocks, dims, TextureFormat::Rgba8, out)
}

/// Decodes raw `ETC2_RGBA8_EAC` mip-0 blocks into a newly allocated tightly packed RGBA8 buffer.
///
/// Validates `blocks.len() == dims.encoded_byte_len()` before allocating the output buffer.
///
/// # Errors
/// Returns [`EncodeError::InputSizeMismatch`] if `blocks.len() != dims.encoded_byte_len()`.
pub fn decode_rgba8(blocks: &[u8], dims: Dimensions) -> Result<Vec<u8>, EncodeError> {
    decode_format_rgba8(blocks, dims, TextureFormat::Rgba8)
}

/// Decodes raw `R11` or `SIGNED_R11` mip-0 blocks into a caller-provided normalized `f32` buffer
/// (`width * height`, in `[0.0, 1.0]` for `R11` or `[-1.0, 1.0]` for `SignedR11`).
///
/// # Errors
/// Returns [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`], or
/// [`EncodeError::OutputSizeMismatch`].
pub(crate) fn decode_r11_f32_into_cancellable<C: CancelCheck>(
    blocks: &[u8],
    dims: Dimensions,
    format: TextureFormat,
    out: &mut [f32],
    cancel: &C,
) -> Result<(), EncodeError> {
    let signed = match format {
        TextureFormat::R11 => false,
        TextureFormat::SignedR11 => true,
        _ => {
            return Err(EncodeError::UnsupportedFormat {
                format: format.canonical_name().to_owned(),
            });
        }
    };
    let expected_blocks = dims.encoded_byte_len_for(format);
    if blocks.len() != expected_blocks {
        return Err(EncodeError::InputSizeMismatch {
            expected: expected_blocks,
            actual: blocks.len(),
        });
    }
    if out.len() != dims.r11_sample_len() {
        return Err(EncodeError::OutputSizeMismatch {
            expected: dims.r11_sample_len(),
            actual: out.len(),
        });
    }

    let w = dims.width() as usize;
    let h = dims.height() as usize;
    let bw = dims.blocks_x() as usize;
    let bh = dims.blocks_y() as usize;

    for by in 0..bh {
        if cancel.is_cancelled() {
            return Err(EncodeError::TaskCancelled);
        }
        let y0 = by * 4;
        let y_max = (h - y0).min(4);
        for bx in 0..bw {
            let x0 = bx * 4;
            let x_max = (w - x0).min(4);
            let off = (by * bw + bx) * 8;
            let mut blk = [0u8; 8];
            blk.copy_from_slice(&blocks[off..off + 8]);

            if signed {
                let raw = decode_signed_r11_block_raw(&blk);
                for y in 0..y_max {
                    let row_off = (y0 + y) * w;
                    for x in 0..x_max {
                        out[row_off + x0 + x] = i11_to_f32(raw[x * 4 + y]);
                    }
                }
            } else {
                let raw = decode_r11_block_raw(&blk);
                for y in 0..y_max {
                    let row_off = (y0 + y) * w;
                    for x in 0..x_max {
                        out[row_off + x0 + x] = u11_to_f32(raw[x * 4 + y]);
                    }
                }
            }
        }
    }

    if cancel.is_cancelled() {
        return Err(EncodeError::TaskCancelled);
    }

    Ok(())
}

/// Decodes raw `R11` or `SIGNED_R11` mip-0 blocks into a caller-provided normalized `f32` buffer
/// (`width * height`, in `[0.0, 1.0]` for `R11` or `[-1.0, 1.0]` for `SignedR11`).
///
/// # Errors
/// Returns [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`], or
/// [`EncodeError::OutputSizeMismatch`].
pub fn decode_r11_f32_into(
    blocks: &[u8],
    dims: Dimensions,
    format: TextureFormat,
    out: &mut [f32],
) -> Result<(), EncodeError> {
    decode_r11_f32_into_cancellable(blocks, dims, format, out, &NeverCancel)
}

/// Decodes raw `R11` or `SIGNED_R11` mip-0 blocks into a newly allocated normalized `f32` vector
/// (`width * height`).
///
/// # Errors
/// Returns [`EncodeError::UnsupportedFormat`] or [`EncodeError::InputSizeMismatch`].
pub fn decode_r11_f32(
    blocks: &[u8],
    dims: Dimensions,
    format: TextureFormat,
) -> Result<Vec<f32>, EncodeError> {
    if !matches!(format, TextureFormat::R11 | TextureFormat::SignedR11) {
        return Err(EncodeError::UnsupportedFormat {
            format: format.canonical_name().to_owned(),
        });
    }
    let expected = dims.encoded_byte_len_for(format);
    if blocks.len() != expected {
        return Err(EncodeError::InputSizeMismatch {
            expected,
            actual: blocks.len(),
        });
    }
    let mut out = vec![0.0f32; dims.r11_sample_len()];
    decode_r11_f32_into(blocks, dims, format, &mut out)?;
    Ok(out)
}

/// Decodes raw `RG11` or `SIGNED_RG11` mip-0 blocks into a caller-provided interleaved normalized
/// `f32` buffer (`width * height * 2`, `[r0, g0, r1, g1, ...]`).
///
/// # Errors
/// Returns [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`], or
/// [`EncodeError::OutputSizeMismatch`].
pub(crate) fn decode_rg11_f32_into_cancellable<C: CancelCheck>(
    blocks: &[u8],
    dims: Dimensions,
    format: TextureFormat,
    out: &mut [f32],
    cancel: &C,
) -> Result<(), EncodeError> {
    let signed = match format {
        TextureFormat::Rg11 => false,
        TextureFormat::SignedRg11 => true,
        _ => {
            return Err(EncodeError::UnsupportedFormat {
                format: format.canonical_name().to_owned(),
            });
        }
    };
    let expected_blocks = dims.encoded_byte_len_for(format);
    if blocks.len() != expected_blocks {
        return Err(EncodeError::InputSizeMismatch {
            expected: expected_blocks,
            actual: blocks.len(),
        });
    }
    if out.len() != dims.rg11_sample_len() {
        return Err(EncodeError::OutputSizeMismatch {
            expected: dims.rg11_sample_len(),
            actual: out.len(),
        });
    }

    let w = dims.width() as usize;
    let h = dims.height() as usize;
    let bw = dims.blocks_x() as usize;
    let bh = dims.blocks_y() as usize;

    for by in 0..bh {
        if cancel.is_cancelled() {
            return Err(EncodeError::TaskCancelled);
        }
        let y0 = by * 4;
        let y_max = (h - y0).min(4);
        for bx in 0..bw {
            let x0 = bx * 4;
            let x_max = (w - x0).min(4);
            let off = (by * bw + bx) * 16;
            let mut blk_r = [0u8; 8];
            let mut blk_g = [0u8; 8];
            blk_r.copy_from_slice(&blocks[off..off + 8]);
            blk_g.copy_from_slice(&blocks[off + 8..off + 16]);

            if signed {
                let raw_r = decode_signed_r11_block_raw(&blk_r);
                let raw_g = decode_signed_r11_block_raw(&blk_g);
                for y in 0..y_max {
                    let row_off = (y0 + y) * w * 2;
                    for x in 0..x_max {
                        let p = x * 4 + y;
                        let dst = row_off + (x0 + x) * 2;
                        out[dst] = i11_to_f32(raw_r[p]);
                        out[dst + 1] = i11_to_f32(raw_g[p]);
                    }
                }
            } else {
                let raw_r = decode_r11_block_raw(&blk_r);
                let raw_g = decode_r11_block_raw(&blk_g);
                for y in 0..y_max {
                    let row_off = (y0 + y) * w * 2;
                    for x in 0..x_max {
                        let p = x * 4 + y;
                        let dst = row_off + (x0 + x) * 2;
                        out[dst] = u11_to_f32(raw_r[p]);
                        out[dst + 1] = u11_to_f32(raw_g[p]);
                    }
                }
            }
        }
    }

    if cancel.is_cancelled() {
        return Err(EncodeError::TaskCancelled);
    }

    Ok(())
}

/// Decodes raw `RG11` or `SIGNED_RG11` mip-0 blocks into a caller-provided interleaved normalized
/// `f32` buffer (`width * height * 2`, `[r0, g0, r1, g1, ...]`).
///
/// # Errors
/// Returns [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`], or
/// [`EncodeError::OutputSizeMismatch`].
pub fn decode_rg11_f32_into(
    blocks: &[u8],
    dims: Dimensions,
    format: TextureFormat,
    out: &mut [f32],
) -> Result<(), EncodeError> {
    decode_rg11_f32_into_cancellable(blocks, dims, format, out, &NeverCancel)
}

/// Decodes raw `RG11` or `SIGNED_RG11` mip-0 blocks into a newly allocated interleaved normalized
/// `f32` vector (`width * height * 2`).
///
/// # Errors
/// Returns [`EncodeError::UnsupportedFormat`], [`EncodeError::InputSizeMismatch`], or
/// [`EncodeError::DimensionsOverflow`].
pub fn decode_rg11_f32(
    blocks: &[u8],
    dims: Dimensions,
    format: TextureFormat,
) -> Result<Vec<f32>, EncodeError> {
    if !matches!(format, TextureFormat::Rg11 | TextureFormat::SignedRg11) {
        return Err(EncodeError::UnsupportedFormat {
            format: format.canonical_name().to_owned(),
        });
    }
    let expected = dims.encoded_byte_len_for(format);
    if blocks.len() != expected {
        return Err(EncodeError::InputSizeMismatch {
            expected,
            actual: blocks.len(),
        });
    }
    let sample_len = dims.rg11_sample_len();
    let _ = sample_len
        .checked_mul(core::mem::size_of::<f32>())
        .filter(|&b| isize::try_from(b).is_ok())
        .ok_or(EncodeError::DimensionsOverflow {
            width: dims.width(),
            height: dims.height(),
        })?;
    let mut out = vec![0.0f32; sample_len];
    decode_rg11_f32_into(blocks, dims, format, &mut out)?;
    Ok(out)
}
