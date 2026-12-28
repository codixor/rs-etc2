//! Pure-Rust OpenGL ES 3.0 ETC1 & 5-mode ETC2 RGB encoder (Planar, Individual, Differential, T, H)
//! with monomorphized linear-u8, sRGB linear-14, and tangent-space `NormalXyz` scorers plus
//! OpenGL ES 3.0 §C.2.3 1-bit punch-through alpha (`RGB8A1` / `SRGB8A1`).

use crate::RgbMode;
use crate::block::{Block4x4, BlockWeights, ErrorMetric};
use crate::format::{SRGB_TO_LIN14, TextureFormat};

/// OpenGL ES 3.0 ETC1/ETC2 luminance modifier tables (Table C.3), indexed by `[cw][ci]`.
pub(crate) const ETC1_MOD: [[i32; 4]; 8] = [
    [2, 8, -2, -8],
    [5, 17, -5, -17],
    [9, 29, -9, -29],
    [13, 42, -13, -42],
    [18, 60, -18, -60],
    [24, 80, -24, -80],
    [33, 106, -33, -106],
    [47, 183, -47, -183],
];

/// OpenGL ES 3.0 ETC2 punch-through Differential modifier tables (Table C.10, `opaque = 0`).
///
/// Index `ci = 2` decodes to transparent black `(0, 0, 0, 0)`; opaque pixels use `ci ∈ {0, 1, 3}`.
pub(crate) const ETC2_PUNCHTHROUGH_MOD: [[i32; 4]; 8] = [
    [0, 8, 0, -8],
    [0, 17, 0, -17],
    [0, 29, 0, -29],
    [0, 42, 0, -42],
    [0, 60, 0, -60],
    [0, 80, 0, -80],
    [0, 106, 0, -106],
    [0, 183, 0, -183],
];

/// OpenGL ES 3.0 ETC2 T-mode and H-mode distance table (Table C.8).
pub(crate) const ETC2_DIST: [i32; 8] = [3, 6, 11, 16, 23, 32, 41, 64];

/// Opaque palette slot indices when `opaque == 0` in punch-through modes (skips `ci = 2`).
const PUNCHTHROUGH_OPAQUE_SLOTS: [usize; 3] = [0, 1, 3];

/// Column-major pixel indices for the two 8-pixel subblocks under `flip = 0` and `flip = 1`.
const SUBBLOCKS: [[[usize; 8]; 2]; 2] = [
    // flip = 0: left (x < 2) and right (x >= 2)
    [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]],
    // flip = 1: top (y < 2) and bottom (y >= 2)
    [[0, 1, 4, 5, 8, 9, 12, 13], [2, 3, 6, 7, 10, 11, 14, 15]],
];

/// Scaling factor converting float normal error (`0.0..=4.2`) into fixed-point `u64`.
const NORMAL_ERR_SCALE: f64 = 1_000_000_000.0;

/// Sign-extends a 3-bit two's complement value (`0..=7`) into `-4..=3`.
#[inline]
pub(crate) const fn sign_extend_3(v: u32) -> i32 {
    let x = (v & 7) as i32;
    if x >= 4 { x - 8 } else { x }
}

/// Bit-replicates a 4-bit value (`0..=15`) to 8 bits.
#[inline]
pub(crate) const fn ext4(v: u8) -> u8 {
    let x = v & 15;
    (x << 4) | x
}

/// Bit-replicates a 5-bit value (`0..=31`) to 8 bits.
#[inline]
pub(crate) const fn ext5(v: u8) -> u8 {
    let x = v & 31;
    (x << 3) | (x >> 2)
}

/// Bit-replicates a 6-bit value (`0..=63`) to 8 bits.
#[inline]
pub(crate) const fn ext6(v: u8) -> u8 {
    let x = v & 63;
    (x << 2) | (x >> 4)
}

/// Bit-replicates a 7-bit value (`0..=127`) to 8 bits.
#[inline]
pub(crate) const fn ext7(v: u8) -> u8 {
    let x = v & 127;
    (x << 1) | (x >> 6)
}

/// Packs a 4-bit RGB triple into a 12-bit lexical comparison key (used by H-mode `da` bit 0).
#[inline]
const fn color4_key(c: [u8; 3]) -> u16 {
    (((c[0] & 15) as u16) << 8) | (((c[1] & 15) as u16) << 4) | ((c[2] & 15) as u16)
}

/// Exact nearest 4-bit quantization lookup table for `0..=255`.
const QUANT4: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut v = 0usize;
    while v < 256 {
        let mut best_q = 0u8;
        let mut best_d = 256i32;
        let mut q = 0u8;
        while q < 16 {
            let e = ext4(q) as i32;
            let d = (v as i32 - e).abs();
            if d < best_d {
                best_d = d;
                best_q = q;
            }
            q += 1;
        }
        lut[v] = best_q;
        v += 1;
    }
    lut
};

/// Exact nearest 5-bit quantization lookup table for `0..=255`.
const QUANT5: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut v = 0usize;
    while v < 256 {
        let mut best_q = 0u8;
        let mut best_d = 256i32;
        let mut q = 0u8;
        while q < 32 {
            let e = ext5(q) as i32;
            let d = (v as i32 - e).abs();
            if d < best_d {
                best_d = d;
                best_q = q;
            }
            q += 1;
        }
        lut[v] = best_q;
        v += 1;
    }
    lut
};

/// Exact nearest 6-bit quantization lookup table for `0..=255`.
const QUANT6: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut v = 0usize;
    while v < 256 {
        let mut best_q = 0u8;
        let mut best_d = 256i32;
        let mut q = 0u8;
        while q < 64 {
            let e = ext6(q) as i32;
            let d = (v as i32 - e).abs();
            if d < best_d {
                best_d = d;
                best_q = q;
            }
            q += 1;
        }
        lut[v] = best_q;
        v += 1;
    }
    lut
};

/// Exact nearest 7-bit quantization lookup table for `0..=255`.
const QUANT7: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut v = 0usize;
    while v < 256 {
        let mut best_q = 0u8;
        let mut best_d = 256i32;
        let mut q = 0u8;
        while q < 128 {
            let e = ext7(q) as i32;
            let d = (v as i32 - e).abs();
            if d < best_d {
                best_d = d;
                best_q = q;
            }
            q += 1;
        }
        lut[v] = best_q;
        v += 1;
    }
    lut
};

#[inline]
fn quant4_i32(v: i32) -> u8 {
    QUANT4[v.clamp(0, 255) as usize]
}

#[inline]
fn quant5_i32(v: i32) -> u8 {
    QUANT5[v.clamp(0, 255) as usize]
}

#[inline]
fn quant6_f64(v: f64) -> u8 {
    QUANT6[v.round().clamp(0.0, 255.0) as usize]
}

#[inline]
fn quant7_f64(v: f64) -> u8 {
    QUANT7[v.round().clamp(0.0, 255.0) as usize]
}

#[inline]
fn to_be_pair(hi: u32, lo: u32) -> [u8; 8] {
    let h = hi.to_be_bytes();
    let l = lo.to_be_bytes();
    [h[0], h[1], h[2], h[3], l[0], l[1], l[2], l[3]]
}

/// Classifies the OpenGL ES 3.0 ETC2 RGB mode encoded in an 8-byte standard RGB block
/// (`RGB8`, `SRGB8`, `RGBA8`, `SRGBA8`).
#[must_use]
pub(crate) fn classify_rgb_mode(blk8: [u8; 8]) -> RgbMode {
    let hi = u32::from_be_bytes([blk8[0], blk8[1], blk8[2], blk8[3]]);
    if ((hi >> 1) & 1) == 0 {
        return RgbMode::Individual;
    }
    let r1 = ((hi >> 27) & 31) as i32;
    let dr = sign_extend_3((hi >> 24) & 7);
    if !(0..=31).contains(&(r1 + dr)) {
        return RgbMode::T;
    }
    let g1 = ((hi >> 19) & 31) as i32;
    let dg = sign_extend_3((hi >> 16) & 7);
    if !(0..=31).contains(&(g1 + dg)) {
        return RgbMode::H;
    }
    let b1 = ((hi >> 11) & 31) as i32;
    let db = sign_extend_3((hi >> 8) & 7);
    if !(0..=31).contains(&(b1 + db)) {
        return RgbMode::Planar;
    }
    RgbMode::Differential
}

/// Classifies the ETC1/ETC2 RGB mode encoded in an 8-byte RGB block according to `format`.
///
/// - For [`TextureFormat::Etc1`], only [`RgbMode::Individual`] (`diff = 0`) and
///   [`RgbMode::Differential`] (`diff = 1`) exist.
/// - For [`TextureFormat::Rgb8A1`] and [`TextureFormat::Srgb8A1`], `Individual` does not exist;
///   bit 33 is the `opaque` bit and `T`/`H`/`Planar`/`Differential` are distinguished regardless
///   of bit 33.
#[must_use]
pub(crate) fn classify_rgb_mode_for_format(blk8: [u8; 8], format: TextureFormat) -> RgbMode {
    let hi = u32::from_be_bytes([blk8[0], blk8[1], blk8[2], blk8[3]]);
    if matches!(format, TextureFormat::Etc1) {
        return if ((hi >> 1) & 1) == 0 {
            RgbMode::Individual
        } else {
            RgbMode::Differential
        };
    }
    if format.is_punchthrough_alpha() {
        let r1 = ((hi >> 27) & 31) as i32;
        let dr = sign_extend_3((hi >> 24) & 7);
        if !(0..=31).contains(&(r1 + dr)) {
            return RgbMode::T;
        }
        let g1 = ((hi >> 19) & 31) as i32;
        let dg = sign_extend_3((hi >> 16) & 7);
        if !(0..=31).contains(&(g1 + dg)) {
            return RgbMode::H;
        }
        let b1 = ((hi >> 11) & 31) as i32;
        let db = sign_extend_3((hi >> 8) & 7);
        if !(0..=31).contains(&(b1 + db)) {
            return RgbMode::Planar;
        }
        return RgbMode::Differential;
    }
    classify_rgb_mode(blk8)
}

/// Packs 16 2-bit palette/modifier indices into the 32-bit `lo` word.
#[inline]
fn pack_lo(ci: &[u8; 16]) -> u32 {
    let mut lo = 0u32;
    for (p, &c) in ci.iter().enumerate() {
        let msb = u32::from((c >> 1) & 1);
        let lsb = u32::from(c & 1);
        lo |= (msb << (p + 16)) | (lsb << p);
    }
    lo
}

/// Packs an ETC2 Planar mode block with proven 16/16 `b1+db` overflow trigger while keeping
/// `r1+dr` and `g1+dg` strictly within `0..=31`.
#[must_use]
pub(crate) fn pack_planar(o: [u8; 3], h: [u8; 3], v: [u8; 3]) -> [u8; 8] {
    let ro = u32::from(o[0] & 63);
    let go = u32::from(o[1] & 127);
    let bo = u32::from(o[2] & 63);
    let rh = u32::from(h[0] & 63);
    let gh = u32::from(h[1] & 127);
    let bh = u32::from(h[2] & 63);
    let rv = u32::from(v[0] & 63);
    let gv = u32::from(v[1] & 127);
    let bv = u32::from(v[2] & 63);

    let mut hi: u32 = (ro << 25)
        | (((go >> 6) & 1) << 24)
        | ((go & 63) << 17)
        | (((bo >> 5) & 1) << 16)
        | (((bo >> 3) & 3) << 11)
        | ((bo & 7) << 7)
        | (((rh >> 1) & 31) << 2)
        | (1 << 1)
        | (rh & 1);

    // Keep r1 + dr in 0..=31 using free bit 31.
    let r1 = ((hi >> 27) & 31) as i32;
    let dr = sign_extend_3((hi >> 24) & 7);
    if r1 + dr < 0 {
        hi |= 1u32 << 31;
    }

    // Keep g1 + dg in 0..=31 using free bit 23.
    let g1 = ((hi >> 19) & 31) as i32;
    let dg = sign_extend_3((hi >> 16) & 7);
    if g1 + dg < 0 {
        hi |= 1u32 << 23;
    }

    // Proven 16/16 b1 + db overflow trigger using free bits 15..=13 and bit 10.
    let b1_low2 = (bo >> 3) & 3;
    let db_low2 = (bo >> 1) & 3;
    if b1_low2 + db_low2 < 4 {
        hi |= 1u32 << 10;
    } else {
        hi |= 7u32 << 13;
    }

    let lo: u32 = (gh << 25) | (bh << 19) | (rv << 13) | (gv << 6) | bv;
    to_be_pair(hi, lo)
}

/// Packs an ETC1/ETC2 Individual mode block (`diff = 0`).
#[must_use]
pub(crate) fn pack_individual(
    flip: bool,
    c0: [u8; 3],
    c1: [u8; 3],
    cw0: u8,
    cw1: u8,
    lo: u32,
) -> [u8; 8] {
    let hi: u32 = (u32::from(c0[0] & 15) << 28)
        | (u32::from(c1[0] & 15) << 24)
        | (u32::from(c0[1] & 15) << 20)
        | (u32::from(c1[1] & 15) << 16)
        | (u32::from(c0[2] & 15) << 12)
        | (u32::from(c1[2] & 15) << 8)
        | (u32::from(cw0 & 7) << 5)
        | (u32::from(cw1 & 7) << 2)
        | u32::from(flip);
    to_be_pair(hi, lo)
}

/// Packs an ETC1/ETC2 Differential mode block with configurable `diff`/`opaque` bit (bit 33),
/// returning `None` if any `base + delta` overflows `0..=31` or any delta is outside `-4..=3`.
#[must_use]
pub(crate) fn pack_differential_with_opaque(
    flip: bool,
    c0: [u8; 3],
    delta: [i8; 3],
    cw0: u8,
    cw1: u8,
    lo: u32,
    opaque: bool,
) -> Option<[u8; 8]> {
    for ch in 0..3 {
        let base = i32::from(c0[ch]);
        let d = i32::from(delta[ch]);
        if !(0..=31).contains(&base) || !(-4..=3).contains(&d) || !(0..=31).contains(&(base + d)) {
            return None;
        }
    }
    let hi: u32 = (u32::from(c0[0] & 31) << 27)
        | (((delta[0] as u32) & 7) << 24)
        | (u32::from(c0[1] & 31) << 19)
        | (((delta[1] as u32) & 7) << 16)
        | (u32::from(c0[2] & 31) << 11)
        | (((delta[2] as u32) & 7) << 8)
        | (u32::from(cw0 & 7) << 5)
        | (u32::from(cw1 & 7) << 2)
        | (u32::from(opaque) << 1)
        | u32::from(flip);
    Some(to_be_pair(hi, lo))
}

/// Packs an ETC1/ETC2 Differential mode block (`diff = 1`).
#[must_use]
pub(crate) fn pack_differential(
    flip: bool,
    c0: [u8; 3],
    delta: [i8; 3],
    cw0: u8,
    cw1: u8,
    lo: u32,
) -> Option<[u8; 8]> {
    pack_differential_with_opaque(flip, c0, delta, cw0, cw1, lo, true)
}

/// Packs an ETC2 T-mode block with configurable `opaque` bit (bit 33) and proven 16/16 `r1+dr` trigger.
#[must_use]
pub(crate) fn pack_t_mode_with_opaque(
    c1: [u8; 3],
    c2: [u8; 3],
    da: u8,
    lo: u32,
    opaque: bool,
) -> [u8; 8] {
    let r1 = u32::from(c1[0] & 15);
    let r1_low2 = (r1 >> 2) & 3;
    let dr_low2 = r1 & 3;
    let trigger = if r1_low2 + dr_low2 < 4 {
        1u32 << 26
    } else {
        7u32 << 29
    };

    let hi: u32 = trigger
        | (r1_low2 << 27)
        | (dr_low2 << 24)
        | (u32::from(c1[1] & 15) << 20)
        | (u32::from(c1[2] & 15) << 16)
        | (u32::from(c2[0] & 15) << 12)
        | (u32::from(c2[1] & 15) << 8)
        | (u32::from(c2[2] & 15) << 4)
        | (((u32::from(da) >> 1) & 3) << 2)
        | (u32::from(opaque) << 1)
        | (u32::from(da) & 1);
    to_be_pair(hi, lo)
}

/// Packs an ETC2 T-mode block (`diff`/`opaque = 1`) with proven 16/16 `r1+dr` overflow trigger.
#[cfg(test)]
#[must_use]
pub(crate) fn pack_t_mode(c1: [u8; 3], c2: [u8; 3], da: u8, lo: u32) -> [u8; 8] {
    pack_t_mode_with_opaque(c1, c2, da, lo, true)
}

/// Shared bit-packing core for H-mode once `(c1, c2, da, lo)` satisfies `(da & 1) == (key1 >= key2)`.
#[inline]
fn pack_h_mode_checked(c1: [u8; 3], c2: [u8; 3], da: u8, lo: u32, opaque: bool) -> [u8; 8] {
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
        | (u32::from(opaque) << 1)
        | ((u32::from(da) >> 1) & 1);

    // Keep r1 + dr in 0..=31 using free bit 31.
    let dr = sign_extend_3((hi >> 24) & 7);
    if (r1 as i32) + dr < 0 {
        hi |= 1u32 << 31;
    }

    // Proven 16/16 g1 + dg overflow trigger using free bits 23..=21 and bit 18.
    let g1_low2 = ((g1 & 1) << 1) | ((b1 >> 3) & 1);
    let dg_low2 = (b1 >> 1) & 3;
    if g1_low2 + dg_low2 < 4 {
        hi |= 1u32 << 18;
    } else {
        hi |= 7u32 << 21;
    }

    to_be_pair(hi, lo)
}

/// Packs an ETC2 H-mode block (`opaque = 1`) with canonical `(c1, c2)` swap (`lo ^= 0xFFFF_0000`).
///
/// Returns `None` if `c1 == c2` and `da` is even (unrepresentable in OpenGL ES 3.0 H-mode).
#[must_use]
pub(crate) fn pack_h_mode(
    mut c1: [u8; 3],
    mut c2: [u8; 3],
    da: u8,
    mut lo: u32,
) -> Option<[u8; 8]> {
    for ch in 0..3 {
        c1[ch] &= 15;
        c2[ch] &= 15;
    }
    let da = da & 7;
    let key1 = color4_key(c1);
    let key2 = color4_key(c2);

    let want_ge = (da & 1) != 0;
    if key1 == key2 {
        if !want_ge {
            return None;
        }
    } else if (key1 > key2) != want_ge {
        core::mem::swap(&mut c1, &mut c2);
        lo ^= 0xFFFF_0000;
    }

    Some(pack_h_mode_checked(c1, c2, da, lo, true))
}

/// Packs an ETC2 H-mode punch-through block (`opaque = 0`).
///
/// **CRITICAL INVARIANT:** Never swaps `(c1, c2)` or flips `lo` (which would turn `ci = 2`
/// transparent pixels into `ci = 0` opaque pixels). Validates `(da & 1) == u8::from(key1 >= key2)`
/// strictly and returns `None` on mismatch.
#[must_use]
pub(crate) fn pack_h_mode_punchthrough(
    mut c1: [u8; 3],
    mut c2: [u8; 3],
    da: u8,
    lo: u32,
) -> Option<[u8; 8]> {
    for ch in 0..3 {
        c1[ch] &= 15;
        c2[ch] &= 15;
    }
    let da = da & 7;
    let key1 = color4_key(c1);
    let key2 = color4_key(c2);
    if (da & 1) != u8::from(key1 >= key2) {
        return None;
    }
    Some(pack_h_mode_checked(c1, c2, da, lo, false))
}

// ============================================================================
// Sealed Internal Monomorphized RgbScorer Abstraction
// ============================================================================

/// Structure-of-Arrays 4-color palette for vectorizable T/H mode evaluation.
#[derive(Clone, Copy)]
struct Palette4Soa {
    pr: [i32; 4],
    pg: [i32; 4],
    pb: [i32; 4],
}

trait RgbScorer {
    /// `true` when channel errors are additive and independent in Planar mode.
    const SEPARABLE_PLANAR: bool;

    fn eval_solid(&self, block: &Block4x4, weights: &BlockWeights, cand: [u8; 3]) -> u64;

    fn eval_planar_channel(
        &self,
        block: &Block4x4,
        weights: &BlockWeights,
        ch: usize,
        qo: u8,
        qh: u8,
        qv: u8,
    ) -> u64;

    fn eval_planar_rgb(
        &self,
        block: &Block4x4,
        weights: &BlockWeights,
        o: [u8; 3],
        h: [u8; 3],
        v: [u8; 3],
    ) -> u64;

    fn eval_palette4(
        &self,
        block: &Block4x4,
        weights: &BlockWeights,
        pal: Palette4Soa,
        bound: u64,
    ) -> (u64, [u8; 16]);

    fn eval_palette4_punchthrough(
        &self,
        block: &Block4x4,
        weights: &BlockWeights,
        pal: Palette4Soa,
        bound: u64,
    ) -> (u64, [u8; 16]);

    fn eval_subblock(
        &self,
        block: &Block4x4,
        weights: &BlockWeights,
        pixels: &[usize; 8],
        base_rgb: [i32; 3],
        cw: usize,
    ) -> (u64, [u8; 8]);

    fn eval_subblock_punchthrough(
        &self,
        block: &Block4x4,
        weights: &BlockWeights,
        pixels: &[usize; 8],
        base_rgb: [i32; 3],
        cw: usize,
    ) -> (u64, [u8; 8]);
}

/// Zero-sized linear 8-bit scorer preserving the exact `u32` inner loop on `Rgba8 + Rec709Alpha`.
struct LinearU8Scorer;

impl RgbScorer for LinearU8Scorer {
    const SEPARABLE_PLANAR: bool = true;

    #[inline]
    fn eval_solid(&self, block: &Block4x4, weights: &BlockWeights, cand: [u8; 3]) -> u64 {
        // All weighted pixels share the same RGB when called from solid fast paths.
        let ref_p = weights.w.iter().position(|&w| w != 0).unwrap_or(0);
        let dr = i32::from(cand[0]) - i32::from(block.r[ref_p]);
        let dg = i32::from(cand[1]) - i32::from(block.g[ref_p]);
        let db = i32::from(cand[2]) - i32::from(block.b[ref_p]);
        u64::from(weights.sum_w)
            * (u64::from(weights.wr) * (dr * dr) as u64
                + u64::from(weights.wg) * (dg * dg) as u64
                + u64::from(weights.wb) * (db * db) as u64)
    }

    #[inline]
    fn eval_planar_channel(
        &self,
        block: &Block4x4,
        weights: &BlockWeights,
        ch: usize,
        qo: u8,
        qh: u8,
        qv: u8,
    ) -> u64 {
        let c = match ch {
            0 => &block.r,
            1 => &block.g,
            _ => &block.b,
        };
        let is_green = ch == 1;
        let (co, ch_v, cv) = if is_green {
            (
                i32::from(ext7(qo)),
                i32::from(ext7(qh)),
                i32::from(ext7(qv)),
            )
        } else {
            (
                i32::from(ext6(qo)),
                i32::from(ext6(qh)),
                i32::from(ext6(qv)),
            )
        };
        let dx = ch_v - co;
        let dy = cv - co;
        let base = 4 * co + 2;

        let mut err = 0u32;
        for x in 0..4i32 {
            let row_base = base + x * dx;
            let x4 = (x as usize) * 4;
            for y in 0..4i32 {
                let p = x4 + (y as usize);
                let pred = ((row_base + y * dy) >> 2).clamp(0, 255);
                let d = i32::from(c[p]) - pred;
                err += u32::from(weights.w[p]) * (d * d) as u32;
            }
        }
        u64::from(err)
    }

    #[inline]
    fn eval_planar_rgb(
        &self,
        block: &Block4x4,
        weights: &BlockWeights,
        o: [u8; 3],
        h: [u8; 3],
        v: [u8; 3],
    ) -> u64 {
        let er = self.eval_planar_channel(block, weights, 0, o[0], h[0], v[0]);
        let eg = self.eval_planar_channel(block, weights, 1, o[1], h[1], v[1]);
        let eb = self.eval_planar_channel(block, weights, 2, o[2], h[2], v[2]);
        u64::from(weights.wr) * er + u64::from(weights.wg) * eg + u64::from(weights.wb) * eb
    }

    #[inline]
    fn eval_palette4(
        &self,
        block: &Block4x4,
        weights: &BlockWeights,
        pal: Palette4Soa,
        bound: u64,
    ) -> (u64, [u8; 16]) {
        let wr = weights.wr;
        let wg = weights.wg;
        let wb = weights.wb;

        let mut total = 0u64;
        let mut ci = [0u8; 16];

        for p in 0..16 {
            let wp = u64::from(weights.w[p]);
            if wp != 0 {
                let r = i32::from(block.r[p]);
                let g = i32::from(block.g[p]);
                let b = i32::from(block.b[p]);

                let mut best_d = u32::MAX;
                let mut best_k = 0u8;
                for k in 0..4 {
                    let dr = r - pal.pr[k];
                    let dg = g - pal.pg[k];
                    let db = b - pal.pb[k];
                    let d = wr * (dr * dr) as u32 + wg * (dg * dg) as u32 + wb * (db * db) as u32;
                    if d < best_d {
                        best_d = d;
                        best_k = k as u8;
                    }
                }
                ci[p] = best_k;
                total += wp * u64::from(best_d);
            }
            if p == 7 && total >= bound {
                return (total, ci);
            }
        }

        (total, ci)
    }

    #[inline]
    fn eval_palette4_punchthrough(
        &self,
        block: &Block4x4,
        weights: &BlockWeights,
        pal: Palette4Soa,
        bound: u64,
    ) -> (u64, [u8; 16]) {
        let wr = weights.wr;
        let wg = weights.wg;
        let wb = weights.wb;

        let mut total = 0u64;
        let mut ci = [2u8; 16];

        for p in 0..16 {
            let wp = u64::from(weights.w[p]);
            if wp != 0 {
                let r = i32::from(block.r[p]);
                let g = i32::from(block.g[p]);
                let b = i32::from(block.b[p]);

                let mut best_d = u32::MAX;
                let mut best_k = 0u8;
                for k in PUNCHTHROUGH_OPAQUE_SLOTS {
                    let dr = r - pal.pr[k];
                    let dg = g - pal.pg[k];
                    let db = b - pal.pb[k];
                    let d = wr * (dr * dr) as u32 + wg * (dg * dg) as u32 + wb * (db * db) as u32;
                    if d < best_d {
                        best_d = d;
                        best_k = k as u8;
                    }
                }
                ci[p] = best_k;
                total += wp * u64::from(best_d);
            }
            if p == 7 && total >= bound {
                return (total, ci);
            }
        }

        (total, ci)
    }

    #[inline]
    fn eval_subblock(
        &self,
        block: &Block4x4,
        weights: &BlockWeights,
        pixels: &[usize; 8],
        base_rgb: [i32; 3],
        cw: usize,
    ) -> (u64, [u8; 8]) {
        let mods = ETC1_MOD[cw];
        let mut pr = [0i32; 4];
        let mut pg = [0i32; 4];
        let mut pb = [0i32; 4];
        for k in 0..4 {
            let m = mods[k];
            pr[k] = (base_rgb[0] + m).clamp(0, 255);
            pg[k] = (base_rgb[1] + m).clamp(0, 255);
            pb[k] = (base_rgb[2] + m).clamp(0, 255);
        }

        let wr = weights.wr;
        let wg = weights.wg;
        let wb = weights.wb;

        let mut total = 0u64;
        let mut codes = [0u8; 8];
        for (slot, &p) in pixels.iter().enumerate() {
            let wp = u64::from(weights.w[p]);
            if wp == 0 {
                continue;
            }
            let r = i32::from(block.r[p]);
            let g = i32::from(block.g[p]);
            let b = i32::from(block.b[p]);

            let mut best_d = u32::MAX;
            let mut best_k = 0u8;
            for k in 0..4 {
                let dr = r - pr[k];
                let dg = g - pg[k];
                let db = b - pb[k];
                let d = wr * (dr * dr) as u32 + wg * (dg * dg) as u32 + wb * (db * db) as u32;
                if d < best_d {
                    best_d = d;
                    best_k = k as u8;
                }
            }
            codes[slot] = best_k;
            total += wp * u64::from(best_d);
        }

        (total, codes)
    }

    #[inline]
    fn eval_subblock_punchthrough(
        &self,
        block: &Block4x4,
        weights: &BlockWeights,
        pixels: &[usize; 8],
        base_rgb: [i32; 3],
        cw: usize,
    ) -> (u64, [u8; 8]) {
        let mods = ETC2_PUNCHTHROUGH_MOD[cw];
        let mut pr = [0i32; 4];
        let mut pg = [0i32; 4];
        let mut pb = [0i32; 4];
        for k in PUNCHTHROUGH_OPAQUE_SLOTS {
            let m = mods[k];
            pr[k] = (base_rgb[0] + m).clamp(0, 255);
            pg[k] = (base_rgb[1] + m).clamp(0, 255);
            pb[k] = (base_rgb[2] + m).clamp(0, 255);
        }

        let wr = weights.wr;
        let wg = weights.wg;
        let wb = weights.wb;

        let mut total = 0u64;
        let mut codes = [2u8; 8];
        for (slot, &p) in pixels.iter().enumerate() {
            let wp = u64::from(weights.w[p]);
            if wp == 0 {
                continue;
            }
            let r = i32::from(block.r[p]);
            let g = i32::from(block.g[p]);
            let b = i32::from(block.b[p]);

            let mut best_d = u32::MAX;
            let mut best_k = 0u8;
            for k in PUNCHTHROUGH_OPAQUE_SLOTS {
                let dr = r - pr[k];
                let dg = g - pg[k];
                let db = b - pb[k];
                let d = wr * (dr * dr) as u32 + wg * (dg * dg) as u32 + wb * (db * db) as u32;
                if d < best_d {
                    best_d = d;
                    best_k = k as u8;
                }
            }
            codes[slot] = best_k;
            total += wp * u64::from(best_d);
        }

        (total, codes)
    }
}

/// Exact linear-light 14-bit sRGB scorer (`SRGB_TO_LIN14`) provably overflow-free in `u64`.
struct SrgbLin14Scorer {
    lr: [i32; 16],
    lg: [i32; 16],
    lb: [i32; 16],
}

impl SrgbLin14Scorer {
    #[inline]
    fn new(block: &Block4x4) -> Self {
        let mut lr = [0i32; 16];
        let mut lg = [0i32; 16];
        let mut lb = [0i32; 16];
        for p in 0..16 {
            lr[p] = SRGB_TO_LIN14[block.r[p] as usize];
            lg[p] = SRGB_TO_LIN14[block.g[p] as usize];
            lb[p] = SRGB_TO_LIN14[block.b[p] as usize];
        }
        Self { lr, lg, lb }
    }
}

impl RgbScorer for SrgbLin14Scorer {
    const SEPARABLE_PLANAR: bool = true;

    #[inline]
    fn eval_solid(&self, _block: &Block4x4, weights: &BlockWeights, cand: [u8; 3]) -> u64 {
        let ref_p = weights.w.iter().position(|&w| w != 0).unwrap_or(0);
        let dr = SRGB_TO_LIN14[cand[0] as usize] - self.lr[ref_p];
        let dg = SRGB_TO_LIN14[cand[1] as usize] - self.lg[ref_p];
        let db = SRGB_TO_LIN14[cand[2] as usize] - self.lb[ref_p];
        u64::from(weights.sum_w)
            * (u64::from(weights.wr) * (dr * dr) as u64
                + u64::from(weights.wg) * (dg * dg) as u64
                + u64::from(weights.wb) * (db * db) as u64)
    }

    #[inline]
    fn eval_planar_channel(
        &self,
        _block: &Block4x4,
        weights: &BlockWeights,
        ch: usize,
        qo: u8,
        qh: u8,
        qv: u8,
    ) -> u64 {
        let src = match ch {
            0 => &self.lr,
            1 => &self.lg,
            _ => &self.lb,
        };
        let (co, ch_v, cv) = if ch == 1 {
            (
                i32::from(ext7(qo)),
                i32::from(ext7(qh)),
                i32::from(ext7(qv)),
            )
        } else {
            (
                i32::from(ext6(qo)),
                i32::from(ext6(qh)),
                i32::from(ext6(qv)),
            )
        };
        let dx = ch_v - co;
        let dy = cv - co;
        let base = 4 * co + 2;

        let mut err = 0u64;
        for x in 0..4i32 {
            let row_base = base + x * dx;
            let x4 = (x as usize) * 4;
            for y in 0..4i32 {
                let p = x4 + (y as usize);
                let pred = ((row_base + y * dy) >> 2).clamp(0, 255) as usize;
                let d = src[p] - SRGB_TO_LIN14[pred];
                err += u64::from(weights.w[p]) * (d * d) as u64;
            }
        }
        err
    }

    #[inline]
    fn eval_planar_rgb(
        &self,
        block: &Block4x4,
        weights: &BlockWeights,
        o: [u8; 3],
        h: [u8; 3],
        v: [u8; 3],
    ) -> u64 {
        let er = self.eval_planar_channel(block, weights, 0, o[0], h[0], v[0]);
        let eg = self.eval_planar_channel(block, weights, 1, o[1], h[1], v[1]);
        let eb = self.eval_planar_channel(block, weights, 2, o[2], h[2], v[2]);
        u64::from(weights.wr) * er + u64::from(weights.wg) * eg + u64::from(weights.wb) * eb
    }

    #[inline]
    fn eval_palette4(
        &self,
        _block: &Block4x4,
        weights: &BlockWeights,
        pal: Palette4Soa,
        bound: u64,
    ) -> (u64, [u8; 16]) {
        let mut lpr = [0i32; 4];
        let mut lpg = [0i32; 4];
        let mut lpb = [0i32; 4];
        for k in 0..4 {
            lpr[k] = SRGB_TO_LIN14[pal.pr[k] as usize];
            lpg[k] = SRGB_TO_LIN14[pal.pg[k] as usize];
            lpb[k] = SRGB_TO_LIN14[pal.pb[k] as usize];
        }

        let wr = u64::from(weights.wr);
        let wg = u64::from(weights.wg);
        let wb = u64::from(weights.wb);

        let mut total = 0u64;
        let mut ci = [0u8; 16];

        for p in 0..16 {
            let wp = u64::from(weights.w[p]);
            if wp != 0 {
                let r = self.lr[p];
                let g = self.lg[p];
                let b = self.lb[p];

                let mut best_d = u64::MAX;
                let mut best_k = 0u8;
                for k in 0..4 {
                    let dr = r - lpr[k];
                    let dg = g - lpg[k];
                    let db = b - lpb[k];
                    let d = wr * (dr * dr) as u64 + wg * (dg * dg) as u64 + wb * (db * db) as u64;
                    if d < best_d {
                        best_d = d;
                        best_k = k as u8;
                    }
                }
                ci[p] = best_k;
                total += wp * best_d;
            }
            if p == 7 && total >= bound {
                return (total, ci);
            }
        }

        (total, ci)
    }

    #[inline]
    fn eval_palette4_punchthrough(
        &self,
        _block: &Block4x4,
        weights: &BlockWeights,
        pal: Palette4Soa,
        bound: u64,
    ) -> (u64, [u8; 16]) {
        let mut lpr = [0i32; 4];
        let mut lpg = [0i32; 4];
        let mut lpb = [0i32; 4];
        for k in PUNCHTHROUGH_OPAQUE_SLOTS {
            lpr[k] = SRGB_TO_LIN14[pal.pr[k] as usize];
            lpg[k] = SRGB_TO_LIN14[pal.pg[k] as usize];
            lpb[k] = SRGB_TO_LIN14[pal.pb[k] as usize];
        }

        let wr = u64::from(weights.wr);
        let wg = u64::from(weights.wg);
        let wb = u64::from(weights.wb);

        let mut total = 0u64;
        let mut ci = [2u8; 16];

        for p in 0..16 {
            let wp = u64::from(weights.w[p]);
            if wp != 0 {
                let r = self.lr[p];
                let g = self.lg[p];
                let b = self.lb[p];

                let mut best_d = u64::MAX;
                let mut best_k = 0u8;
                for k in PUNCHTHROUGH_OPAQUE_SLOTS {
                    let dr = r - lpr[k];
                    let dg = g - lpg[k];
                    let db = b - lpb[k];
                    let d = wr * (dr * dr) as u64 + wg * (dg * dg) as u64 + wb * (db * db) as u64;
                    if d < best_d {
                        best_d = d;
                        best_k = k as u8;
                    }
                }
                ci[p] = best_k;
                total += wp * best_d;
            }
            if p == 7 && total >= bound {
                return (total, ci);
            }
        }

        (total, ci)
    }

    #[inline]
    fn eval_subblock(
        &self,
        _block: &Block4x4,
        weights: &BlockWeights,
        pixels: &[usize; 8],
        base_rgb: [i32; 3],
        cw: usize,
    ) -> (u64, [u8; 8]) {
        let mods = ETC1_MOD[cw];
        let mut lpr = [0i32; 4];
        let mut lpg = [0i32; 4];
        let mut lpb = [0i32; 4];
        for k in 0..4 {
            let m = mods[k];
            lpr[k] = SRGB_TO_LIN14[(base_rgb[0] + m).clamp(0, 255) as usize];
            lpg[k] = SRGB_TO_LIN14[(base_rgb[1] + m).clamp(0, 255) as usize];
            lpb[k] = SRGB_TO_LIN14[(base_rgb[2] + m).clamp(0, 255) as usize];
        }

        let wr = u64::from(weights.wr);
        let wg = u64::from(weights.wg);
        let wb = u64::from(weights.wb);

        let mut total = 0u64;
        let mut codes = [0u8; 8];
        for (slot, &p) in pixels.iter().enumerate() {
            let wp = u64::from(weights.w[p]);
            if wp == 0 {
                continue;
            }
            let r = self.lr[p];
            let g = self.lg[p];
            let b = self.lb[p];

            let mut best_d = u64::MAX;
            let mut best_k = 0u8;
            for k in 0..4 {
                let dr = r - lpr[k];
                let dg = g - lpg[k];
                let db = b - lpb[k];
                let d = wr * (dr * dr) as u64 + wg * (dg * dg) as u64 + wb * (db * db) as u64;
                if d < best_d {
                    best_d = d;
                    best_k = k as u8;
                }
            }
            codes[slot] = best_k;
            total += wp * best_d;
        }

        (total, codes)
    }

    #[inline]
    fn eval_subblock_punchthrough(
        &self,
        _block: &Block4x4,
        weights: &BlockWeights,
        pixels: &[usize; 8],
        base_rgb: [i32; 3],
        cw: usize,
    ) -> (u64, [u8; 8]) {
        let mods = ETC2_PUNCHTHROUGH_MOD[cw];
        let mut lpr = [0i32; 4];
        let mut lpg = [0i32; 4];
        let mut lpb = [0i32; 4];
        for k in PUNCHTHROUGH_OPAQUE_SLOTS {
            let m = mods[k];
            lpr[k] = SRGB_TO_LIN14[(base_rgb[0] + m).clamp(0, 255) as usize];
            lpg[k] = SRGB_TO_LIN14[(base_rgb[1] + m).clamp(0, 255) as usize];
            lpb[k] = SRGB_TO_LIN14[(base_rgb[2] + m).clamp(0, 255) as usize];
        }

        let wr = u64::from(weights.wr);
        let wg = u64::from(weights.wg);
        let wb = u64::from(weights.wb);

        let mut total = 0u64;
        let mut codes = [2u8; 8];
        for (slot, &p) in pixels.iter().enumerate() {
            let wp = u64::from(weights.w[p]);
            if wp == 0 {
                continue;
            }
            let r = self.lr[p];
            let g = self.lg[p];
            let b = self.lb[p];

            let mut best_d = u64::MAX;
            let mut best_k = 0u8;
            for k in PUNCHTHROUGH_OPAQUE_SLOTS {
                let dr = r - lpr[k];
                let dg = g - lpg[k];
                let db = b - lpb[k];
                let d = wr * (dr * dr) as u64 + wg * (dg * dg) as u64 + wb * (db * db) as u64;
                if d < best_d {
                    best_d = d;
                    best_k = k as u8;
                }
            }
            codes[slot] = best_k;
            total += wp * best_d;
        }

        (total, codes)
    }
}

/// Converts 8-bit RGB `[0..=255]` to unit normal `(ux, uy, uz)` and length `len` in `[-1, 1]^3`.
#[inline]
fn decode_unit_normal(r: i32, g: i32, b: i32) -> (f32, f32, f32, f32) {
    const SCALE: f32 = 2.0 / 255.0;
    let x = (r as f32).mul_add(SCALE, -1.0);
    let y = (g as f32).mul_add(SCALE, -1.0);
    let z = (b as f32).mul_add(SCALE, -1.0);
    let len_sq = x.mul_add(x, y.mul_add(y, z * z));
    let len = len_sq.sqrt();
    if len > 1e-6 {
        let inv = 1.0 / len;
        (x * inv, y * inv, z * inv, len)
    } else {
        (0.0, 0.0, 1.0, 0.0)
    }
}

/// Evaluates exact angular + length normal error `2*(1 - dot(u_s, u_d)) + 0.05*(L_d - L_s)^2`
/// using the cancellation-free unit-vector identity `||u_s - u_d||^2 = 2*(1 - dot)` with pure FMAs.
#[inline]
fn normal_pair_error(
    sx: f32,
    sy: f32,
    sz: f32,
    sl: f32,
    px: f32,
    py: f32,
    pz: f32,
    pl: f32,
) -> f32 {
    let dx = sx - px;
    let dy = sy - py;
    let dz = sz - pz;
    let dl = pl - sl;
    dx.mul_add(dx, dy.mul_add(dy, dz.mul_add(dz, 0.05 * dl * dl)))
}

#[inline]
fn scale_normal_err(err_f: f64) -> u64 {
    if !err_f.is_finite() || err_f <= 0.0 {
        0
    } else {
        (err_f * NORMAL_ERR_SCALE).round() as u64
    }
}

/// Tangent-space normal map scorer precomputing unit normals & lengths once per 4x4 block.
///
/// Normalizes the 4 palette colors ONCE per candidate (`4 sqrt`s instead of `64`) and evaluates
/// angular + length distortion using pure FMAs inside pixel loops.
struct NormalXyzScorer {
    ux: [f32; 16],
    uy: [f32; 16],
    uz: [f32; 16],
    len: [f32; 16],
}

impl NormalXyzScorer {
    #[inline]
    fn new(block: &Block4x4) -> Self {
        let mut ux = [0.0f32; 16];
        let mut uy = [0.0f32; 16];
        let mut uz = [1.0f32; 16];
        let mut len = [1.0f32; 16];
        for p in 0..16 {
            let (x, y, z, l) = decode_unit_normal(
                i32::from(block.r[p]),
                i32::from(block.g[p]),
                i32::from(block.b[p]),
            );
            ux[p] = x;
            uy[p] = y;
            uz[p] = z;
            len[p] = l;
        }
        Self { ux, uy, uz, len }
    }
}

impl RgbScorer for NormalXyzScorer {
    const SEPARABLE_PLANAR: bool = false;

    #[inline]
    fn eval_solid(&self, _block: &Block4x4, weights: &BlockWeights, cand: [u8; 3]) -> u64 {
        let (px, py, pz, pl) =
            decode_unit_normal(i32::from(cand[0]), i32::from(cand[1]), i32::from(cand[2]));
        let mut total = 0.0f64;
        for p in 0..16 {
            if weights.w[p] == 0 {
                continue;
            }
            let e = normal_pair_error(
                self.ux[p],
                self.uy[p],
                self.uz[p],
                self.len[p],
                px,
                py,
                pz,
                pl,
            );
            total += f64::from(e);
        }
        scale_normal_err(total)
    }

    #[inline]
    fn eval_planar_channel(
        &self,
        _block: &Block4x4,
        _weights: &BlockWeights,
        _ch: usize,
        _qo: u8,
        _qh: u8,
        _qv: u8,
    ) -> u64 {
        // Unused because SEPARABLE_PLANAR == false.
        0
    }

    #[inline]
    fn eval_planar_rgb(
        &self,
        _block: &Block4x4,
        weights: &BlockWeights,
        o: [u8; 3],
        h: [u8; 3],
        v: [u8; 3],
    ) -> u64 {
        let ro = i32::from(ext6(o[0]));
        let go = i32::from(ext7(o[1]));
        let bo = i32::from(ext6(o[2]));
        let drx = i32::from(ext6(h[0])) - ro;
        let dry = i32::from(ext6(v[0])) - ro;
        let dgx = i32::from(ext7(h[1])) - go;
        let dgy = i32::from(ext7(v[1])) - go;
        let dbx = i32::from(ext6(h[2])) - bo;
        let dby = i32::from(ext6(v[2])) - bo;
        let br0 = 4 * ro + 2;
        let bg0 = 4 * go + 2;
        let bb0 = 4 * bo + 2;

        let mut total = 0.0f64;
        for x in 0..4i32 {
            let rx = br0 + x * drx;
            let gx = bg0 + x * dgx;
            let bx = bb0 + x * dbx;
            let x4 = (x as usize) * 4;
            for y in 0..4i32 {
                let p = x4 + (y as usize);
                if weights.w[p] == 0 {
                    continue;
                }
                let rr = ((rx + y * dry) >> 2).clamp(0, 255);
                let gg = ((gx + y * dgy) >> 2).clamp(0, 255);
                let bb = ((bx + y * dby) >> 2).clamp(0, 255);
                let (px, py, pz, pl) = decode_unit_normal(rr, gg, bb);
                let e = normal_pair_error(
                    self.ux[p],
                    self.uy[p],
                    self.uz[p],
                    self.len[p],
                    px,
                    py,
                    pz,
                    pl,
                );
                total += f64::from(e);
            }
        }
        scale_normal_err(total)
    }

    #[inline]
    fn eval_palette4(
        &self,
        _block: &Block4x4,
        weights: &BlockWeights,
        pal: Palette4Soa,
        bound: u64,
    ) -> (u64, [u8; 16]) {
        // Normalize the 4 palette colors ONCE per candidate (4 sqrts instead of 64).
        let mut px = [0.0f32; 4];
        let mut py = [0.0f32; 4];
        let mut pz = [1.0f32; 4];
        let mut pl = [1.0f32; 4];
        for k in 0..4 {
            let (x, y, z, l) = decode_unit_normal(pal.pr[k], pal.pg[k], pal.pb[k]);
            px[k] = x;
            py[k] = y;
            pz[k] = z;
            pl[k] = l;
        }

        let mut total = 0.0f64;
        let mut ci = [0u8; 16];
        for p in 0..16 {
            if weights.w[p] != 0 {
                let sx = self.ux[p];
                let sy = self.uy[p];
                let sz = self.uz[p];
                let sl = self.len[p];

                let mut best_d = f32::INFINITY;
                let mut best_k = 0u8;
                for k in 0..4 {
                    let d = normal_pair_error(sx, sy, sz, sl, px[k], py[k], pz[k], pl[k]);
                    if d < best_d {
                        best_d = d;
                        best_k = k as u8;
                    }
                }
                ci[p] = best_k;
                total += f64::from(best_d);
            }
            if p == 7 {
                let partial = scale_normal_err(total);
                if partial >= bound {
                    return (partial, ci);
                }
            }
        }

        (scale_normal_err(total), ci)
    }

    #[inline]
    fn eval_palette4_punchthrough(
        &self,
        _block: &Block4x4,
        weights: &BlockWeights,
        pal: Palette4Soa,
        bound: u64,
    ) -> (u64, [u8; 16]) {
        let mut px = [0.0f32; 4];
        let mut py = [0.0f32; 4];
        let mut pz = [1.0f32; 4];
        let mut pl = [1.0f32; 4];
        for k in PUNCHTHROUGH_OPAQUE_SLOTS {
            let (x, y, z, l) = decode_unit_normal(pal.pr[k], pal.pg[k], pal.pb[k]);
            px[k] = x;
            py[k] = y;
            pz[k] = z;
            pl[k] = l;
        }

        let mut total = 0.0f64;
        let mut ci = [2u8; 16];
        for p in 0..16 {
            if weights.w[p] != 0 {
                let sx = self.ux[p];
                let sy = self.uy[p];
                let sz = self.uz[p];
                let sl = self.len[p];

                let mut best_d = f32::INFINITY;
                let mut best_k = 0u8;
                for k in PUNCHTHROUGH_OPAQUE_SLOTS {
                    let d = normal_pair_error(sx, sy, sz, sl, px[k], py[k], pz[k], pl[k]);
                    if d < best_d {
                        best_d = d;
                        best_k = k as u8;
                    }
                }
                ci[p] = best_k;
                total += f64::from(best_d);
            }
            if p == 7 {
                let partial = scale_normal_err(total);
                if partial >= bound {
                    return (partial, ci);
                }
            }
        }

        (scale_normal_err(total), ci)
    }

    #[inline]
    fn eval_subblock(
        &self,
        _block: &Block4x4,
        weights: &BlockWeights,
        pixels: &[usize; 8],
        base_rgb: [i32; 3],
        cw: usize,
    ) -> (u64, [u8; 8]) {
        let mods = ETC1_MOD[cw];
        let mut px = [0.0f32; 4];
        let mut py = [0.0f32; 4];
        let mut pz = [1.0f32; 4];
        let mut pl = [1.0f32; 4];
        for k in 0..4 {
            let m = mods[k];
            let (x, y, z, l) = decode_unit_normal(
                (base_rgb[0] + m).clamp(0, 255),
                (base_rgb[1] + m).clamp(0, 255),
                (base_rgb[2] + m).clamp(0, 255),
            );
            px[k] = x;
            py[k] = y;
            pz[k] = z;
            pl[k] = l;
        }

        let mut total = 0.0f64;
        let mut codes = [0u8; 8];
        for (slot, &p) in pixels.iter().enumerate() {
            if weights.w[p] == 0 {
                continue;
            }
            let sx = self.ux[p];
            let sy = self.uy[p];
            let sz = self.uz[p];
            let sl = self.len[p];

            let mut best_d = f32::INFINITY;
            let mut best_k = 0u8;
            for k in 0..4 {
                let d = normal_pair_error(sx, sy, sz, sl, px[k], py[k], pz[k], pl[k]);
                if d < best_d {
                    best_d = d;
                    best_k = k as u8;
                }
            }
            codes[slot] = best_k;
            total += f64::from(best_d);
        }

        (scale_normal_err(total), codes)
    }

    #[inline]
    fn eval_subblock_punchthrough(
        &self,
        _block: &Block4x4,
        weights: &BlockWeights,
        pixels: &[usize; 8],
        base_rgb: [i32; 3],
        cw: usize,
    ) -> (u64, [u8; 8]) {
        let mods = ETC2_PUNCHTHROUGH_MOD[cw];
        let mut px = [0.0f32; 4];
        let mut py = [0.0f32; 4];
        let mut pz = [1.0f32; 4];
        let mut pl = [1.0f32; 4];
        for k in PUNCHTHROUGH_OPAQUE_SLOTS {
            let m = mods[k];
            let (x, y, z, l) = decode_unit_normal(
                (base_rgb[0] + m).clamp(0, 255),
                (base_rgb[1] + m).clamp(0, 255),
                (base_rgb[2] + m).clamp(0, 255),
            );
            px[k] = x;
            py[k] = y;
            pz[k] = z;
            pl[k] = l;
        }

        let mut total = 0.0f64;
        let mut codes = [2u8; 8];
        for (slot, &p) in pixels.iter().enumerate() {
            if weights.w[p] == 0 {
                continue;
            }
            let sx = self.ux[p];
            let sy = self.uy[p];
            let sz = self.uz[p];
            let sl = self.len[p];

            let mut best_d = f32::INFINITY;
            let mut best_k = 0u8;
            for k in PUNCHTHROUGH_OPAQUE_SLOTS {
                let d = normal_pair_error(sx, sy, sz, sl, px[k], py[k], pz[k], pl[k]);
                if d < best_d {
                    best_d = d;
                    best_k = k as u8;
                }
            }
            codes[slot] = best_k;
            total += f64::from(best_d);
        }

        (scale_normal_err(total), codes)
    }
}

// ============================================================================
// Solid-Color Fast Paths
// ============================================================================

/// Encodes a solid-color block for standard 5-mode ETC2 (`allow_planar = true`) or
/// ETC1 (`allow_planar = false`, Individual + Differential only).
fn encode_solid_rgb<S: RgbScorer>(
    scorer: &S,
    block: &Block4x4,
    weights: &BlockWeights,
    rgb: [u8; 3],
    allow_planar: bool,
) -> ([u8; 8], RgbMode, u64) {
    let sr = i32::from(rgb[0]);
    let sg = i32::from(rgb[1]);
    let sb = i32::from(rgb[2]);

    let mut best_bytes = [0u8; 8];
    let mut best_mode = RgbMode::Differential;
    let mut best_err = u64::MAX;

    if allow_planar {
        let mut ro = QUANT6[rgb[0] as usize];
        let mut go = QUANT7[rgb[1] as usize];
        let mut bo = QUANT6[rgb[2] as usize];
        let mut planar_err = scorer.eval_solid(block, weights, [ext6(ro), ext7(go), ext6(bo)]);

        if !S::SEPARABLE_PLANAR && planar_err > 0 {
            for ch in 0..3 {
                let max_q: i32 = if ch == 1 { 127 } else { 63 };
                let cur = match ch {
                    0 => ro,
                    1 => go,
                    _ => bo,
                };
                for step in [-1i32, 1i32] {
                    let cand_q = i32::from(cur) + step;
                    if !(0..=max_q).contains(&cand_q) {
                        continue;
                    }
                    let (nr, ng, nb) = match ch {
                        0 => (cand_q as u8, go, bo),
                        1 => (ro, cand_q as u8, bo),
                        _ => (ro, go, cand_q as u8),
                    };
                    let e = scorer.eval_solid(block, weights, [ext6(nr), ext7(ng), ext6(nb)]);
                    if e < planar_err {
                        planar_err = e;
                        ro = nr;
                        go = ng;
                        bo = nb;
                    }
                }
            }
        }

        best_bytes = pack_planar([ro, go, bo], [ro, go, bo], [ro, go, bo]);
        best_mode = RgbMode::Planar;
        best_err = planar_err;

        if best_err == 0 {
            return (best_bytes, best_mode, 0);
        }
    }

    // Check constant Differential across all 8 modifier tables (4 codes each).
    for (cw, mods) in ETC1_MOD.iter().enumerate() {
        for (ci, &m) in mods.iter().enumerate() {
            let r5 = quant5_i32(sr - m);
            let g5 = quant5_i32(sg - m);
            let b5 = quant5_i32(sb - m);
            let cand = [
                (i32::from(ext5(r5)) + m).clamp(0, 255) as u8,
                (i32::from(ext5(g5)) + m).clamp(0, 255) as u8,
                (i32::from(ext5(b5)) + m).clamp(0, 255) as u8,
            ];
            let err = scorer.eval_solid(block, weights, cand);
            if err < best_err {
                let lo = pack_lo(&[ci as u8; 16]);
                if let Some(bytes) =
                    pack_differential(false, [r5, g5, b5], [0, 0, 0], cw as u8, cw as u8, lo)
                {
                    best_err = err;
                    best_bytes = bytes;
                    best_mode = RgbMode::Differential;
                    if best_err == 0 {
                        return (best_bytes, best_mode, 0);
                    }
                }
            }
        }
    }

    // For ETC1 (where Planar is disallowed), also check constant Individual if not exact yet.
    if !allow_planar && best_err > 0 {
        for (cw, mods) in ETC1_MOD.iter().enumerate() {
            for (ci, &m) in mods.iter().enumerate() {
                let r4 = quant4_i32(sr - m);
                let g4 = quant4_i32(sg - m);
                let b4 = quant4_i32(sb - m);
                let cand = [
                    (i32::from(ext4(r4)) + m).clamp(0, 255) as u8,
                    (i32::from(ext4(g4)) + m).clamp(0, 255) as u8,
                    (i32::from(ext4(b4)) + m).clamp(0, 255) as u8,
                ];
                let err = scorer.eval_solid(block, weights, cand);
                if err < best_err {
                    let lo = pack_lo(&[ci as u8; 16]);
                    best_err = err;
                    best_bytes =
                        pack_individual(false, [r4, g4, b4], [r4, g4, b4], cw as u8, cw as u8, lo);
                    best_mode = RgbMode::Individual;
                    if best_err == 0 {
                        return (best_bytes, best_mode, 0);
                    }
                }
            }
        }
    }

    (best_bytes, best_mode, best_err)
}

/// Encodes a mixed-alpha punch-through block whose opaque pixels all share identical RGB
/// using constant Differential (`opaque = 0`, transparent pixels forced to `ci = 2`).
fn encode_solid_rgb_punchthrough<S: RgbScorer>(
    scorer: &S,
    block: &Block4x4,
    weights: &BlockWeights,
    rgb: [u8; 3],
) -> ([u8; 8], RgbMode, u64) {
    let sr = i32::from(rgb[0]);
    let sg = i32::from(rgb[1]);
    let sb = i32::from(rgb[2]);

    let mut best_bytes = [0u8; 8];
    let mut best_err = u64::MAX;

    for (cw, mods) in ETC2_PUNCHTHROUGH_MOD.iter().enumerate() {
        for ci in PUNCHTHROUGH_OPAQUE_SLOTS {
            let m = mods[ci];
            let r5 = quant5_i32(sr - m);
            let g5 = quant5_i32(sg - m);
            let b5 = quant5_i32(sb - m);
            let cand = [
                (i32::from(ext5(r5)) + m).clamp(0, 255) as u8,
                (i32::from(ext5(g5)) + m).clamp(0, 255) as u8,
                (i32::from(ext5(b5)) + m).clamp(0, 255) as u8,
            ];
            let err = scorer.eval_solid(block, weights, cand);
            if err < best_err {
                let mut codes = [2u8; 16];
                for p in 0..16 {
                    if weights.w[p] != 0 {
                        codes[p] = ci as u8;
                    }
                }
                let lo = pack_lo(&codes);
                if let Some(bytes) = pack_differential_with_opaque(
                    false,
                    [r5, g5, b5],
                    [0, 0, 0],
                    cw as u8,
                    cw as u8,
                    lo,
                    false,
                ) {
                    best_err = err;
                    best_bytes = bytes;
                    if best_err == 0 {
                        return (best_bytes, RgbMode::Differential, 0);
                    }
                }
            }
        }
    }

    (best_bytes, RgbMode::Differential, best_err)
}

// ============================================================================
// Mode 1: Planar Solver (Separable Per-Channel + Joint 9-Param NormalXyz CD)
// ============================================================================

fn refine_planar_channel<S: RgbScorer>(
    scorer: &S,
    block: &Block4x4,
    weights: &BlockWeights,
    ch: usize,
    mut qo: u8,
    mut qh: u8,
    mut qv: u8,
    effort: u8,
) -> (u8, u8, u8, u64) {
    let max_q: i32 = if ch == 1 { 127 } else { 63 };
    let mut best_err = scorer.eval_planar_channel(block, weights, ch, qo, qh, qv);
    if best_err == 0 || effort == 0 {
        return (qo, qh, qv, best_err);
    }

    let max_passes = match effort {
        0..=15 => 1,
        16..=34 => 2,
        35..=59 => 4,
        60..=84 => 6,
        _ => 10,
    };

    for _ in 0..max_passes {
        let mut improved = false;

        for step in [-1i32, 1i32] {
            let cand = i32::from(qo) + step;
            if (0..=max_q).contains(&cand) {
                let e = scorer.eval_planar_channel(block, weights, ch, cand as u8, qh, qv);
                if e < best_err {
                    best_err = e;
                    qo = cand as u8;
                    improved = true;
                    break;
                }
            }
        }
        for step in [-1i32, 1i32] {
            let cand = i32::from(qh) + step;
            if (0..=max_q).contains(&cand) {
                let e = scorer.eval_planar_channel(block, weights, ch, qo, cand as u8, qv);
                if e < best_err {
                    best_err = e;
                    qh = cand as u8;
                    improved = true;
                    break;
                }
            }
        }
        for step in [-1i32, 1i32] {
            let cand = i32::from(qv) + step;
            if (0..=max_q).contains(&cand) {
                let e = scorer.eval_planar_channel(block, weights, ch, qo, qh, cand as u8);
                if e < best_err {
                    best_err = e;
                    qv = cand as u8;
                    improved = true;
                    break;
                }
            }
        }

        if effort >= 35 {
            for step in [-1i32, 1i32] {
                let no = (i32::from(qo) + step).clamp(0, max_q) as u8;
                let nh = (i32::from(qh) + step).clamp(0, max_q) as u8;
                let nv = (i32::from(qv) + step).clamp(0, max_q) as u8;
                if no != qo || nh != qh || nv != qv {
                    let e = scorer.eval_planar_channel(block, weights, ch, no, nh, nv);
                    if e < best_err {
                        best_err = e;
                        qo = no;
                        qh = nh;
                        qv = nv;
                        improved = true;
                        break;
                    }
                }
            }
        }

        if effort >= 60 {
            for step in [-1i32, 1i32] {
                let no = i32::from(qo) + step;
                let nh = i32::from(qh) - step;
                if (0..=max_q).contains(&no) && (0..=max_q).contains(&nh) {
                    let e = scorer.eval_planar_channel(block, weights, ch, no as u8, nh as u8, qv);
                    if e < best_err {
                        best_err = e;
                        qo = no as u8;
                        qh = nh as u8;
                        improved = true;
                        break;
                    }
                }
            }
            for step in [-1i32, 1i32] {
                let no = i32::from(qo) + step;
                let nv = i32::from(qv) - step;
                if (0..=max_q).contains(&no) && (0..=max_q).contains(&nv) {
                    let e = scorer.eval_planar_channel(block, weights, ch, no as u8, qh, nv as u8);
                    if e < best_err {
                        best_err = e;
                        qo = no as u8;
                        qv = nv as u8;
                        improved = true;
                        break;
                    }
                }
            }
        }

        if !improved || best_err == 0 {
            break;
        }
    }

    (qo, qh, qv, best_err)
}

/// Joint 9-parameter coordinate descent for non-separable Planar metrics (`NormalXyz`).
fn refine_planar_joint<S: RgbScorer>(
    scorer: &S,
    block: &Block4x4,
    weights: &BlockWeights,
    mut o: [u8; 3],
    mut h: [u8; 3],
    mut v: [u8; 3],
    effort: u8,
) -> ([u8; 3], [u8; 3], [u8; 3], u64) {
    let mut best_err = scorer.eval_planar_rgb(block, weights, o, h, v);
    if best_err == 0 || effort == 0 {
        return (o, h, v, best_err);
    }

    let max_passes = match effort {
        0..=15 => 1,
        16..=34 => 2,
        35..=59 => 4,
        60..=84 => 6,
        _ => 10,
    };

    for _ in 0..max_passes {
        let mut improved = false;

        for ch in 0..3 {
            let max_q: i32 = if ch == 1 { 127 } else { 63 };

            for step in [-1i32, 1i32] {
                let cand = i32::from(o[ch]) + step;
                if (0..=max_q).contains(&cand) {
                    let mut no = o;
                    no[ch] = cand as u8;
                    let e = scorer.eval_planar_rgb(block, weights, no, h, v);
                    if e < best_err {
                        best_err = e;
                        o = no;
                        improved = true;
                        break;
                    }
                }
            }

            for step in [-1i32, 1i32] {
                let cand = i32::from(h[ch]) + step;
                if (0..=max_q).contains(&cand) {
                    let mut nh = h;
                    nh[ch] = cand as u8;
                    let e = scorer.eval_planar_rgb(block, weights, o, nh, v);
                    if e < best_err {
                        best_err = e;
                        h = nh;
                        improved = true;
                        break;
                    }
                }
            }

            for step in [-1i32, 1i32] {
                let cand = i32::from(v[ch]) + step;
                if (0..=max_q).contains(&cand) {
                    let mut nv = v;
                    nv[ch] = cand as u8;
                    let e = scorer.eval_planar_rgb(block, weights, o, h, nv);
                    if e < best_err {
                        best_err = e;
                        v = nv;
                        improved = true;
                        break;
                    }
                }
            }

            if effort >= 35 {
                for step in [-1i32, 1i32] {
                    let mut no = o;
                    let mut nh = h;
                    let mut nv = v;
                    no[ch] = (i32::from(o[ch]) + step).clamp(0, max_q) as u8;
                    nh[ch] = (i32::from(h[ch]) + step).clamp(0, max_q) as u8;
                    nv[ch] = (i32::from(v[ch]) + step).clamp(0, max_q) as u8;
                    if no[ch] != o[ch] || nh[ch] != h[ch] || nv[ch] != v[ch] {
                        let e = scorer.eval_planar_rgb(block, weights, no, nh, nv);
                        if e < best_err {
                            best_err = e;
                            o = no;
                            h = nh;
                            v = nv;
                            improved = true;
                            break;
                        }
                    }
                }
            }

            if effort >= 60 {
                for step in [-1i32, 1i32] {
                    let co = i32::from(o[ch]) + step;
                    let ch_n = i32::from(h[ch]) - step;
                    if (0..=max_q).contains(&co) && (0..=max_q).contains(&ch_n) {
                        let mut no = o;
                        let mut nh = h;
                        no[ch] = co as u8;
                        nh[ch] = ch_n as u8;
                        let e = scorer.eval_planar_rgb(block, weights, no, nh, v);
                        if e < best_err {
                            best_err = e;
                            o = no;
                            h = nh;
                            improved = true;
                            break;
                        }
                    }
                }
                for step in [-1i32, 1i32] {
                    let co = i32::from(o[ch]) + step;
                    let cv_n = i32::from(v[ch]) - step;
                    if (0..=max_q).contains(&co) && (0..=max_q).contains(&cv_n) {
                        let mut no = o;
                        let mut nv = v;
                        no[ch] = co as u8;
                        nv[ch] = cv_n as u8;
                        let e = scorer.eval_planar_rgb(block, weights, no, h, nv);
                        if e < best_err {
                            best_err = e;
                            o = no;
                            v = nv;
                            improved = true;
                            break;
                        }
                    }
                }
            }
        }

        if !improved || best_err == 0 {
            break;
        }
    }

    (o, h, v, best_err)
}

/// Precomputed 3x3 weighted normal-equation inverse for Planar least squares.
enum PlanarLsSolver {
    Uniform,
    Weighted { adj: [[f64; 3]; 3], inv_det: f64 },
    Degenerate { inv_sum_w: f64 },
}

impl PlanarLsSolver {
    fn new(weights: &BlockWeights) -> Self {
        if weights.uniform {
            return Self::Uniform;
        }
        let mut s1 = 0.0f64;
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut sxx = 0.0f64;
        let mut sxy = 0.0f64;
        let mut syy = 0.0f64;

        for x in 0..4 {
            let xf = x as f64;
            for y in 0..4 {
                let yf = y as f64;
                let w = f64::from(weights.w[x * 4 + y]);
                s1 += w;
                sx += w * xf;
                sy += w * yf;
                sxx += w * xf * xf;
                sxy += w * xf * yf;
                syy += w * yf * yf;
            }
        }

        let c00 = sxx * syy - sxy * sxy;
        let c01 = -(sx * syy - sxy * sy);
        let c02 = sx * sxy - sxx * sy;
        let c11 = s1 * syy - sy * sy;
        let c12 = -(s1 * sxy - sx * sy);
        let c22 = s1 * sxx - sx * sx;
        let det = s1 * c00 + sx * c01 + sy * c02;

        if det.abs() > 1e-6 {
            Self::Weighted {
                adj: [[c00, c01, c02], [c01, c11, c12], [c02, c12, c22]],
                inv_det: 1.0 / det,
            }
        } else {
            Self::Degenerate {
                inv_sum_w: 1.0 / f64::from(weights.sum_w),
            }
        }
    }

    fn fit(&self, c: &[u8; 16], w: &[u8; 16]) -> (f64, f64, f64) {
        match *self {
            Self::Uniform => {
                let mut sum = 0.0f64;
                let mut sum_dx = 0.0f64;
                let mut sum_dy = 0.0f64;
                for x in 0..4 {
                    let ux = (x as f64) - 1.5;
                    for y in 0..4 {
                        let uy = (y as f64) - 1.5;
                        let cf = f64::from(c[x * 4 + y]);
                        sum += cf;
                        sum_dx += ux * cf;
                        sum_dy += uy * cf;
                    }
                }
                let b = sum_dx * 0.05;
                let d = sum_dy * 0.05;
                let a = sum * 0.0625 - 1.5 * b - 1.5 * d;
                (a, a + 4.0 * b, a + 4.0 * d)
            }
            Self::Weighted { adj, inv_det } => {
                let mut r0 = 0.0f64;
                let mut r1 = 0.0f64;
                let mut r2 = 0.0f64;
                for x in 0..4 {
                    let xf = x as f64;
                    for y in 0..4 {
                        let yf = y as f64;
                        let p = x * 4 + y;
                        let wc = f64::from(w[p]) * f64::from(c[p]);
                        r0 += wc;
                        r1 += wc * xf;
                        r2 += wc * yf;
                    }
                }
                let a = (adj[0][0] * r0 + adj[0][1] * r1 + adj[0][2] * r2) * inv_det;
                let b = (adj[1][0] * r0 + adj[1][1] * r1 + adj[1][2] * r2) * inv_det;
                let d = (adj[2][0] * r0 + adj[2][1] * r1 + adj[2][2] * r2) * inv_det;
                (a, a + 4.0 * b, a + 4.0 * d)
            }
            Self::Degenerate { inv_sum_w } => {
                let mut sum = 0.0f64;
                for p in 0..16 {
                    sum += f64::from(w[p]) * f64::from(c[p]);
                }
                let m = sum * inv_sum_w;
                (m, m, m)
            }
        }
    }
}

fn encode_planar<S: RgbScorer>(
    scorer: &S,
    block: &Block4x4,
    weights: &BlockWeights,
    effort: u8,
) -> ([u8; 8], u64) {
    let solver = PlanarLsSolver::new(weights);
    let (ro_f, rh_f, rv_f) = solver.fit(&block.r, &weights.w);
    let (go_f, gh_f, gv_f) = solver.fit(&block.g, &weights.w);
    let (bo_f, bh_f, bv_f) = solver.fit(&block.b, &weights.w);

    let o_init = [quant6_f64(ro_f), quant7_f64(go_f), quant6_f64(bo_f)];
    let h_init = [quant6_f64(rh_f), quant7_f64(gh_f), quant6_f64(bh_f)];
    let v_init = [quant6_f64(rv_f), quant7_f64(gv_f), quant6_f64(bv_f)];

    if S::SEPARABLE_PLANAR {
        let (ro, rh, rv, err_r) = refine_planar_channel(
            scorer, block, weights, 0, o_init[0], h_init[0], v_init[0], effort,
        );
        let (go, gh, gv, err_g) = refine_planar_channel(
            scorer, block, weights, 1, o_init[1], h_init[1], v_init[1], effort,
        );
        let (bo, bh, bv, err_b) = refine_planar_channel(
            scorer, block, weights, 2, o_init[2], h_init[2], v_init[2], effort,
        );
        let total_err = u64::from(weights.wr) * err_r
            + u64::from(weights.wg) * err_g
            + u64::from(weights.wb) * err_b;
        (
            pack_planar([ro, go, bo], [rh, gh, bh], [rv, gv, bv]),
            total_err,
        )
    } else {
        let (o, h, v, total_err) =
            refine_planar_joint(scorer, block, weights, o_init, h_init, v_init, effort);
        (pack_planar(o, h, v), total_err)
    }
}

// ============================================================================
// Mode 2 & Mode 3: Individual & Differential Subblock Solvers
// ============================================================================

#[inline]
fn eval_subblock_mode<S: RgbScorer, const PUNCHTHROUGH: bool>(
    scorer: &S,
    block: &Block4x4,
    weights: &BlockWeights,
    pixels: &[usize; 8],
    base_rgb: [i32; 3],
    cw: usize,
) -> (u64, [u8; 8]) {
    if PUNCHTHROUGH {
        scorer.eval_subblock_punchthrough(block, weights, pixels, base_rgb, cw)
    } else {
        scorer.eval_subblock(block, weights, pixels, base_rgb, cw)
    }
}

/// Evaluates all 8 modifier tables for a subblock at fixed 8-bit `base_rgb`, returning
/// `(best_err, best_cw, best_codes)`.
#[inline]
fn best_cw_for_subblock<S: RgbScorer, const PUNCHTHROUGH: bool>(
    scorer: &S,
    block: &Block4x4,
    weights: &BlockWeights,
    pixels: &[usize; 8],
    base_rgb: [i32; 3],
) -> (u64, u8, [u8; 8]) {
    let mut best_err = u64::MAX;
    let mut best_cw = 0u8;
    let mut best_codes = if PUNCHTHROUGH { [2u8; 8] } else { [0u8; 8] };
    for cw in 0..8 {
        let (err, codes) =
            eval_subblock_mode::<S, PUNCHTHROUGH>(scorer, block, weights, pixels, base_rgb, cw);
        if err < best_err {
            best_err = err;
            best_cw = cw as u8;
            best_codes = codes;
            if best_err == 0 {
                break;
            }
        }
    }
    (best_err, best_cw, best_codes)
}

/// Computes weighted mean RGB for an 8-pixel subblock (returns `(mean_rgb_f64, sum_w)`).
#[inline]
fn subblock_weighted_mean(
    block: &Block4x4,
    weights: &BlockWeights,
    pixels: &[usize; 8],
) -> ([f64; 3], u32) {
    let mut sr = 0u32;
    let mut sg = 0u32;
    let mut sb = 0u32;
    let mut sw = 0u32;
    for &p in pixels {
        let wp = u32::from(weights.w[p]);
        if wp == 0 {
            continue;
        }
        sr += wp * u32::from(block.r[p]);
        sg += wp * u32::from(block.g[p]);
        sb += wp * u32::from(block.b[p]);
        sw += wp;
    }
    if sw == 0 {
        return ([0.0, 0.0, 0.0], 0);
    }
    let inv = 1.0 / f64::from(sw);
    (
        [
            f64::from(sr) * inv,
            f64::from(sg) * inv,
            f64::from(sb) * inv,
        ],
        sw,
    )
}

/// Computes exact weighted modifier-refitted continuous target base RGB for a subblock:
/// `mean_w(rgb[p] - mod[cw][codes[p]])`.
#[inline]
fn refit_subblock_target<const PUNCHTHROUGH: bool>(
    block: &Block4x4,
    weights: &BlockWeights,
    pixels: &[usize; 8],
    cw: usize,
    codes: [u8; 8],
) -> ([f64; 3], u32) {
    let mods = if PUNCHTHROUGH {
        ETC2_PUNCHTHROUGH_MOD[cw]
    } else {
        ETC1_MOD[cw]
    };
    let mut sr = 0i32;
    let mut sg = 0i32;
    let mut sb = 0i32;
    let mut sw = 0u32;
    for (slot, &p) in pixels.iter().enumerate() {
        let wp = u32::from(weights.w[p]);
        if wp == 0 {
            continue;
        }
        let m = mods[usize::from(codes[slot])];
        let wi = wp as i32;
        sr += wi * (i32::from(block.r[p]) - m);
        sg += wi * (i32::from(block.g[p]) - m);
        sb += wi * (i32::from(block.b[p]) - m);
        sw += wp;
    }
    if sw == 0 {
        return ([0.0, 0.0, 0.0], 0);
    }
    let inv = 1.0 / f64::from(sw);
    (
        [
            f64::from(sr) * inv,
            f64::from(sg) * inv,
            f64::from(sb) * inv,
        ],
        sw,
    )
}

/// Solves a single Individual-mode subblock (4-bit base color + `cw`).
fn solve_individual_subblock<S: RgbScorer>(
    scorer: &S,
    block: &Block4x4,
    weights: &BlockWeights,
    pixels: &[usize; 8],
    effort: u8,
) -> ([u8; 3], u8, [u8; 8], u64) {
    let (mean, sw) = subblock_weighted_mean(block, weights, pixels);
    if sw == 0 {
        return ([0, 0, 0], 0, [0; 8], 0);
    }

    let q_init = [
        quant4_i32(mean[0].round() as i32),
        quant4_i32(mean[1].round() as i32),
        quant4_i32(mean[2].round() as i32),
    ];
    let base_init = [
        i32::from(ext4(q_init[0])),
        i32::from(ext4(q_init[1])),
        i32::from(ext4(q_init[2])),
    ];

    let mut table_results = [([0u8; 3], 0u8, [0u8; 8], u64::MAX); 8];
    for (cw, slot) in table_results.iter_mut().enumerate() {
        let (mut err, mut codes) = scorer.eval_subblock(block, weights, pixels, base_init, cw);
        let mut q = q_init;

        if effort >= 16 && err > 0 {
            let (target, _) = refit_subblock_target::<false>(block, weights, pixels, cw, codes);
            let q_refit = [
                quant4_i32(target[0].round() as i32),
                quant4_i32(target[1].round() as i32),
                quant4_i32(target[2].round() as i32),
            ];
            if q_refit != q {
                let base_r = [
                    i32::from(ext4(q_refit[0])),
                    i32::from(ext4(q_refit[1])),
                    i32::from(ext4(q_refit[2])),
                ];
                let (e2, c2) = scorer.eval_subblock(block, weights, pixels, base_r, cw);
                if e2 < err {
                    err = e2;
                    codes = c2;
                    q = q_refit;
                }
            }
        }
        *slot = (q, cw as u8, codes, err);
    }

    for i in 1..8 {
        let mut j = i;
        while j > 0 && table_results[j].3 < table_results[j - 1].3 {
            table_results.swap(j, j - 1);
            j -= 1;
        }
    }

    let mut best = table_results[0];
    if best.3 == 0 || effort < 16 {
        return best;
    }

    let top_k = match effort {
        16..=34 => 1,
        35..=59 => 2,
        _ => 4,
    };

    for &(mut q, cw, mut codes, mut err) in table_results.iter().take(top_k) {
        if err == 0 {
            best = (q, cw, codes, 0);
            break;
        }
        if effort >= 85 {
            let q0 = q;
            for dr in -1i32..=1 {
                let nr = i32::from(q0[0]) + dr;
                if !(0..=15).contains(&nr) {
                    continue;
                }
                for dg in -1i32..=1 {
                    let ng = i32::from(q0[1]) + dg;
                    if !(0..=15).contains(&ng) {
                        continue;
                    }
                    for db in -1i32..=1 {
                        let nb = i32::from(q0[2]) + db;
                        if !(0..=15).contains(&nb) {
                            continue;
                        }
                        if dr == 0 && dg == 0 && db == 0 {
                            continue;
                        }
                        let cand = [nr as u8, ng as u8, nb as u8];
                        let base_c = [
                            i32::from(ext4(cand[0])),
                            i32::from(ext4(cand[1])),
                            i32::from(ext4(cand[2])),
                        ];
                        let (e, c) =
                            scorer.eval_subblock(block, weights, pixels, base_c, usize::from(cw));
                        if e < err {
                            err = e;
                            q = cand;
                            codes = c;
                        }
                    }
                }
            }
        } else {
            let max_passes = if effort >= 60 { 2 } else { 1 };
            for _ in 0..max_passes {
                let mut improved = false;
                for ch in 0..3 {
                    let orig = i32::from(q[ch]);
                    for step in [-1i32, 1i32] {
                        let nc = orig + step;
                        if !(0..=15).contains(&nc) {
                            continue;
                        }
                        let mut cand = q;
                        cand[ch] = nc as u8;
                        let base_c = [
                            i32::from(ext4(cand[0])),
                            i32::from(ext4(cand[1])),
                            i32::from(ext4(cand[2])),
                        ];
                        let (e, c) =
                            scorer.eval_subblock(block, weights, pixels, base_c, usize::from(cw));
                        if e < err {
                            err = e;
                            q = cand;
                            codes = c;
                            improved = true;
                            break;
                        }
                    }
                }
                if !improved || err == 0 {
                    break;
                }
            }
        }

        if err < best.3 {
            best = (q, cw, codes, err);
            if best.3 == 0 {
                break;
            }
        }
    }

    best
}

fn encode_individual<S: RgbScorer>(
    scorer: &S,
    block: &Block4x4,
    weights: &BlockWeights,
    effort: u8,
    upper_bound: u64,
) -> Option<([u8; 8], u64)> {
    let mut best_bytes: Option<[u8; 8]> = None;
    let mut best_err = upper_bound;

    for (flip_idx, sb_idx) in SUBBLOCKS.iter().enumerate() {
        let (c0, cw0, codes0, err0) =
            solve_individual_subblock(scorer, block, weights, &sb_idx[0], effort);
        if err0 >= best_err {
            continue;
        }
        let (c1, cw1, codes1, err1) =
            solve_individual_subblock(scorer, block, weights, &sb_idx[1], effort);
        let total = err0 + err1;
        if total < best_err {
            let mut full_ci = [0u8; 16];
            for slot in 0..8 {
                full_ci[sb_idx[0][slot]] = codes0[slot];
                full_ci[sb_idx[1][slot]] = codes1[slot];
            }
            best_err = total;
            best_bytes = Some(pack_individual(
                flip_idx == 1,
                c0,
                c1,
                cw0,
                cw1,
                pack_lo(&full_ci),
            ));
            if best_err == 0 {
                break;
            }
        }
    }

    best_bytes.map(|b| (b, best_err))
}

/// Projects two continuous target channel values `(t0, t1)` with subblock weights `(w0, w1)`
/// onto exact 5-bit Differential base `(v1, dv)` with `v1 in 0..=31`, `dv in -4..=3`, and
/// `v1 + dv in 0..=31`.
///
/// Handles arbitrary out-of-gamut continuous targets (e.g. modifier-refit values in `-183..=438`).
#[inline]
pub(crate) fn project_differential_channel(t0: f64, w0: u32, t1: f64, w1: u32) -> (u8, i8) {
    if w0 == 0 && w1 == 0 {
        return (0, 0);
    }
    if w0 == 0 {
        return (quant5_i32(t1.round() as i32), 0);
    }
    if w1 == 0 {
        return (quant5_i32(t0.round() as i32), 0);
    }

    let v1_free = i32::from(quant5_i32(t0.round() as i32));
    let v2_free = i32::from(quant5_i32(t1.round() as i32));
    let diff = v2_free - v1_free;
    if (-4..=3).contains(&diff) {
        return (v1_free as u8, diff as i8);
    }

    let fw0 = f64::from(w0);
    let fw1 = f64::from(w1);
    let inv_w = 1.0 / (fw0 + fw1);

    if diff > 3 {
        let s0 = t0 * (31.0 / 255.0);
        let s1 = t1 * (31.0 / 255.0) - 3.0;
        let est = (((fw0 * s0 + fw1 * s1) * inv_w).round() as i32).clamp(0, 28);
        let lo = (est - 1).max(0);
        let hi = (est + 1).min(28);
        let mut best_v1 = lo;
        let mut best_cost = f64::INFINITY;
        for v1 in lo..=hi {
            let e0 = f64::from(ext5(v1 as u8)) - t0;
            let e1 = f64::from(ext5((v1 + 3) as u8)) - t1;
            let cost = fw0 * e0 * e0 + fw1 * e1 * e1;
            if cost < best_cost {
                best_cost = cost;
                best_v1 = v1;
            }
        }
        (best_v1 as u8, 3)
    } else {
        let s0 = t0 * (31.0 / 255.0);
        let s1 = t1 * (31.0 / 255.0) + 4.0;
        let est = (((fw0 * s0 + fw1 * s1) * inv_w).round() as i32).clamp(4, 31);
        let lo = (est - 1).max(4);
        let hi = (est + 1).min(31);
        let mut best_v1 = lo;
        let mut best_cost = f64::INFINITY;
        for v1 in lo..=hi {
            let e0 = f64::from(ext5(v1 as u8)) - t0;
            let e1 = f64::from(ext5((v1 - 4) as u8)) - t1;
            let cost = fw0 * e0 * e0 + fw1 * e1 * e1;
            if cost < best_cost {
                best_cost = cost;
                best_v1 = v1;
            }
        }
        (best_v1 as u8, -4)
    }
}

fn project_differential_rgb(t0: [f64; 3], w0: u32, t1: [f64; 3], w1: u32) -> ([u8; 3], [i8; 3]) {
    let (r1, dr) = project_differential_channel(t0[0], w0, t1[0], w1);
    let (g1, dg) = project_differential_channel(t0[1], w0, t1[1], w1);
    let (b1, db) = project_differential_channel(t0[2], w0, t1[2], w1);
    ([r1, g1, b1], [dr, dg, db])
}

#[inline]
fn diff_bases_8bit(c0: [u8; 3], delta: [i8; 3]) -> ([i32; 3], [i32; 3]) {
    let b0 = [
        i32::from(ext5(c0[0])),
        i32::from(ext5(c0[1])),
        i32::from(ext5(c0[2])),
    ];
    let b1 = [
        i32::from(ext5((i32::from(c0[0]) + i32::from(delta[0])) as u8)),
        i32::from(ext5((i32::from(c0[1]) + i32::from(delta[1])) as u8)),
        i32::from(ext5((i32::from(c0[2]) + i32::from(delta[2])) as u8)),
    ];
    (b0, b1)
}

fn encode_differential<S: RgbScorer, const PUNCHTHROUGH: bool>(
    scorer: &S,
    block: &Block4x4,
    weights: &BlockWeights,
    effort: u8,
) -> Option<([u8; 8], u64)> {
    let mut best_bytes: Option<[u8; 8]> = None;
    let mut best_err = u64::MAX;

    let refit_iters = match effort {
        0..=34 => 1,
        35..=59 => 2,
        _ => 3,
    };
    let cd_passes = match effort {
        0..=15 => 0,
        16..=34 => 1,
        35..=59 => 2,
        60..=84 => 3,
        _ => 4,
    };

    for (flip_idx, sb_idx) in SUBBLOCKS.iter().enumerate() {
        let (m0, w0) = subblock_weighted_mean(block, weights, &sb_idx[0]);
        let (m1, w1) = subblock_weighted_mean(block, weights, &sb_idx[1]);
        let (mut c0, mut delta) = project_differential_rgb(m0, w0, m1, w1);

        let (b0, b1) = diff_bases_8bit(c0, delta);
        let (mut err0, mut cw0, mut codes0) =
            best_cw_for_subblock::<S, PUNCHTHROUGH>(scorer, block, weights, &sb_idx[0], b0);
        let (mut err1, mut cw1, mut codes1) =
            best_cw_for_subblock::<S, PUNCHTHROUGH>(scorer, block, weights, &sb_idx[1], b1);

        // Coupled modifier refit loop.
        for _ in 0..refit_iters {
            if err0 + err1 == 0 {
                break;
            }
            let (t0, rw0) = refit_subblock_target::<PUNCHTHROUGH>(
                block,
                weights,
                &sb_idx[0],
                usize::from(cw0),
                codes0,
            );
            let (t1, rw1) = refit_subblock_target::<PUNCHTHROUGH>(
                block,
                weights,
                &sb_idx[1],
                usize::from(cw1),
                codes1,
            );
            let (nc0, ndelta) = project_differential_rgb(t0, rw0, t1, rw1);
            if nc0 == c0 && ndelta == delta {
                break;
            }
            let (nb0, nb1) = diff_bases_8bit(nc0, ndelta);
            let (ne0, ncw0, ncodes0) =
                best_cw_for_subblock::<S, PUNCHTHROUGH>(scorer, block, weights, &sb_idx[0], nb0);
            let (ne1, ncw1, ncodes1) =
                best_cw_for_subblock::<S, PUNCHTHROUGH>(scorer, block, weights, &sb_idx[1], nb1);
            if ne0 + ne1 < err0 + err1 {
                c0 = nc0;
                delta = ndelta;
                err0 = ne0;
                cw0 = ncw0;
                codes0 = ncodes0;
                err1 = ne1;
                cw1 = ncw1;
                codes1 = ncodes1;
            } else {
                break;
            }
        }

        // Coupled coordinate descent on (v1, v2) subject to v1, v2 in 0..=31 and v2 - v1 in -4..=3.
        let recheck_all_tables = effort >= 60;
        for _ in 0..cd_passes {
            if err0 + err1 == 0 {
                break;
            }
            let mut improved = false;

            for ch in 0..3 {
                let v1 = i32::from(c0[ch]);
                let v2 = v1 + i32::from(delta[ch]);

                // 1) Move v1 alone by ±1.
                for step in [-1i32, 1i32] {
                    let nv1 = v1 + step;
                    let nd = v2 - nv1;
                    if !(0..=31).contains(&nv1) || !(-4..=3).contains(&nd) {
                        continue;
                    }
                    let mut nc0 = c0;
                    let mut ndelta = delta;
                    nc0[ch] = nv1 as u8;
                    ndelta[ch] = nd as i8;
                    let (nb0, _) = diff_bases_8bit(nc0, ndelta);
                    let (ne0, ncw0, ncodes0) = if recheck_all_tables {
                        best_cw_for_subblock::<S, PUNCHTHROUGH>(
                            scorer, block, weights, &sb_idx[0], nb0,
                        )
                    } else {
                        let (e, cs) = eval_subblock_mode::<S, PUNCHTHROUGH>(
                            scorer,
                            block,
                            weights,
                            &sb_idx[0],
                            nb0,
                            usize::from(cw0),
                        );
                        (e, cw0, cs)
                    };
                    if ne0 < err0 {
                        c0 = nc0;
                        delta = ndelta;
                        err0 = ne0;
                        cw0 = ncw0;
                        codes0 = ncodes0;
                        improved = true;
                        break;
                    }
                }

                let v1 = i32::from(c0[ch]);
                let v2 = v1 + i32::from(delta[ch]);

                // 2) Move v2 alone by ±1.
                for step in [-1i32, 1i32] {
                    let nv2 = v2 + step;
                    let nd = nv2 - v1;
                    if !(0..=31).contains(&nv2) || !(-4..=3).contains(&nd) {
                        continue;
                    }
                    let mut ndelta = delta;
                    ndelta[ch] = nd as i8;
                    let (_, nb1) = diff_bases_8bit(c0, ndelta);
                    let (ne1, ncw1, ncodes1) = if recheck_all_tables {
                        best_cw_for_subblock::<S, PUNCHTHROUGH>(
                            scorer, block, weights, &sb_idx[1], nb1,
                        )
                    } else {
                        let (e, cs) = eval_subblock_mode::<S, PUNCHTHROUGH>(
                            scorer,
                            block,
                            weights,
                            &sb_idx[1],
                            nb1,
                            usize::from(cw1),
                        );
                        (e, cw1, cs)
                    };
                    if ne1 < err1 {
                        delta = ndelta;
                        err1 = ne1;
                        cw1 = ncw1;
                        codes1 = ncodes1;
                        improved = true;
                        break;
                    }
                }

                // 3) Coupled (v1±1, v2±1) shift when delta is saturated at -4 or +3.
                if delta[ch] == -4 || delta[ch] == 3 {
                    let v1 = i32::from(c0[ch]);
                    let v2 = v1 + i32::from(delta[ch]);
                    for step in [-1i32, 1i32] {
                        let nv1 = v1 + step;
                        let nv2 = v2 + step;
                        if !(0..=31).contains(&nv1) || !(0..=31).contains(&nv2) {
                            continue;
                        }
                        let mut nc0 = c0;
                        nc0[ch] = nv1 as u8;
                        let (nb0, nb1) = diff_bases_8bit(nc0, delta);
                        let (ne0, ncw0, ncodes0) = if recheck_all_tables {
                            best_cw_for_subblock::<S, PUNCHTHROUGH>(
                                scorer, block, weights, &sb_idx[0], nb0,
                            )
                        } else {
                            let (e, cs) = eval_subblock_mode::<S, PUNCHTHROUGH>(
                                scorer,
                                block,
                                weights,
                                &sb_idx[0],
                                nb0,
                                usize::from(cw0),
                            );
                            (e, cw0, cs)
                        };
                        if ne0 >= err0 + err1 {
                            continue;
                        }
                        let (ne1, ncw1, ncodes1) = if recheck_all_tables {
                            best_cw_for_subblock::<S, PUNCHTHROUGH>(
                                scorer, block, weights, &sb_idx[1], nb1,
                            )
                        } else {
                            let (e, cs) = eval_subblock_mode::<S, PUNCHTHROUGH>(
                                scorer,
                                block,
                                weights,
                                &sb_idx[1],
                                nb1,
                                usize::from(cw1),
                            );
                            (e, cw1, cs)
                        };
                        if ne0 + ne1 < err0 + err1 {
                            c0 = nc0;
                            err0 = ne0;
                            cw0 = ncw0;
                            codes0 = ncodes0;
                            err1 = ne1;
                            cw1 = ncw1;
                            codes1 = ncodes1;
                            improved = true;
                            break;
                        }
                    }
                }
            }

            if improved && !recheck_all_tables {
                let (b0, b1) = diff_bases_8bit(c0, delta);
                let (ne0, ncw0, ncodes0) =
                    best_cw_for_subblock::<S, PUNCHTHROUGH>(scorer, block, weights, &sb_idx[0], b0);
                if ne0 < err0 {
                    err0 = ne0;
                    cw0 = ncw0;
                    codes0 = ncodes0;
                }
                let (ne1, ncw1, ncodes1) =
                    best_cw_for_subblock::<S, PUNCHTHROUGH>(scorer, block, weights, &sb_idx[1], b1);
                if ne1 < err1 {
                    err1 = ne1;
                    cw1 = ncw1;
                    codes1 = ncodes1;
                }
            }

            if !improved {
                break;
            }
        }

        let total = err0 + err1;
        if total < best_err {
            let mut full_ci = [0u8; 16];
            for slot in 0..8 {
                full_ci[sb_idx[0][slot]] = codes0[slot];
                full_ci[sb_idx[1][slot]] = codes1[slot];
            }
            if let Some(packed) = pack_differential_with_opaque(
                flip_idx == 1,
                c0,
                delta,
                cw0,
                cw1,
                pack_lo(&full_ci),
                !PUNCHTHROUGH,
            ) {
                best_err = total;
                best_bytes = Some(packed);
                if best_err == 0 {
                    break;
                }
            }
        }
    }

    best_bytes.map(|b| (b, best_err))
}

// ============================================================================
// Shared 2-Cluster Seeding + T-Mode & H-Mode Solvers
// ============================================================================

/// Fixed-capacity list of deduplicated 4-bit seed pairs `(c0, c1)`.
struct SeedPairs {
    pairs: [([u8; 3], [u8; 3]); 4],
    len: usize,
}

impl SeedPairs {
    fn new() -> Self {
        Self {
            pairs: [([0; 3], [0; 3]); 4],
            len: 0,
        }
    }

    fn push_unique(&mut self, a: [u8; 3], b: [u8; 3]) {
        if self.len >= self.pairs.len() {
            return;
        }
        let ka = color4_key(a);
        let kb = color4_key(b);
        let (lo, hi) = if ka <= kb { (a, b) } else { (b, a) };
        for existing in self.pairs.iter().take(self.len) {
            if *existing == (lo, hi) {
                return;
            }
        }
        self.pairs[self.len] = (lo, hi);
        self.len += 1;
    }

    fn as_slice(&self) -> &[([u8; 3], [u8; 3])] {
        &self.pairs[..self.len]
    }
}

fn kmeans_2cluster_quant4(
    block: &Block4x4,
    weights: &BlockWeights,
    mut c0: [f64; 3],
    mut c1: [f64; 3],
    iters: usize,
) -> ([u8; 3], [u8; 3]) {
    let wr = f64::from(weights.wr);
    let wg = f64::from(weights.wg);
    let wb = f64::from(weights.wb);

    for _ in 0..iters {
        let mut s0 = [0.0f64; 3];
        let mut s1 = [0.0f64; 3];
        let mut w0 = 0.0f64;
        let mut w1 = 0.0f64;

        for p in 0..16 {
            let wp = f64::from(weights.w[p]);
            if wp == 0.0 {
                continue;
            }
            let r = f64::from(block.r[p]);
            let g = f64::from(block.g[p]);
            let b = f64::from(block.b[p]);

            let d0 = wr * (r - c0[0]).powi(2) + wg * (g - c0[1]).powi(2) + wb * (b - c0[2]).powi(2);
            let d1 = wr * (r - c1[0]).powi(2) + wg * (g - c1[1]).powi(2) + wb * (b - c1[2]).powi(2);
            if d0 <= d1 {
                s0[0] += wp * r;
                s0[1] += wp * g;
                s0[2] += wp * b;
                w0 += wp;
            } else {
                s1[0] += wp * r;
                s1[1] += wp * g;
                s1[2] += wp * b;
                w1 += wp;
            }
        }

        if w0 > 0.0 {
            c0 = [s0[0] / w0, s0[1] / w0, s0[2] / w0];
        }
        if w1 > 0.0 {
            c1 = [s1[0] / w1, s1[1] / w1, s1[2] / w1];
        }
    }

    (
        [
            quant4_i32(c0[0].round() as i32),
            quant4_i32(c0[1].round() as i32),
            quant4_i32(c0[2].round() as i32),
        ],
        [
            quant4_i32(c1[0].round() as i32),
            quant4_i32(c1[1].round() as i32),
            quant4_i32(c1[2].round() as i32),
        ],
    )
}

fn compute_cluster_seeds(block: &Block4x4, weights: &BlockWeights, effort: u8) -> SeedPairs {
    let mut seeds = SeedPairs::new();

    let mut mr = 0.0f64;
    let mut mg = 0.0f64;
    let mut mb = 0.0f64;
    let inv_sw = 1.0 / f64::from(weights.sum_w);
    for p in 0..16 {
        let wp = f64::from(weights.w[p]);
        if wp == 0.0 {
            continue;
        }
        mr += wp * f64::from(block.r[p]);
        mg += wp * f64::from(block.g[p]);
        mb += wp * f64::from(block.b[p]);
    }
    mr *= inv_sw;
    mg *= inv_sw;
    mb *= inv_sw;

    let wr = f64::from(weights.wr);
    let wg = f64::from(weights.wg);
    let wb = f64::from(weights.wb);

    let mut far0 = 0usize;
    let mut far0_d = -1.0f64;
    for p in 0..16 {
        if weights.w[p] == 0 {
            continue;
        }
        let dr = f64::from(block.r[p]) - mr;
        let dg = f64::from(block.g[p]) - mg;
        let db = f64::from(block.b[p]) - mb;
        let d = wr * dr * dr + wg * dg * dg + wb * db * db;
        if d > far0_d {
            far0_d = d;
            far0 = p;
        }
    }

    let mut cxx = 0.0f64;
    let mut cxy = 0.0f64;
    let mut cxz = 0.0f64;
    let mut cyy = 0.0f64;
    let mut cyz = 0.0f64;
    let mut czz = 0.0f64;
    for p in 0..16 {
        let wp = f64::from(weights.w[p]);
        if wp == 0.0 {
            continue;
        }
        let dr = f64::from(block.r[p]) - mr;
        let dg = f64::from(block.g[p]) - mg;
        let db = f64::from(block.b[p]) - mb;
        cxx += wp * dr * dr;
        cxy += wp * dr * dg;
        cxz += wp * dr * db;
        cyy += wp * dg * dg;
        cyz += wp * dg * db;
        czz += wp * db * db;
    }

    let mut ax = [
        f64::from(block.r[far0]) - mr,
        f64::from(block.g[far0]) - mg,
        f64::from(block.b[far0]) - mb,
    ];
    if ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2] < 1e-6 {
        ax = [1.0, 1.0, 1.0];
    }
    for _ in 0..3 {
        let nx = cxx * ax[0] + cxy * ax[1] + cxz * ax[2];
        let ny = cxy * ax[0] + cyy * ax[1] + cyz * ax[2];
        let nz = cxz * ax[0] + cyz * ax[1] + czz * ax[2];
        let norm = (nx * nx + ny * ny + nz * nz).sqrt();
        if norm > 1e-9 {
            ax = [nx / norm, ny / norm, nz / norm];
        } else {
            break;
        }
    }

    let mut s_lo = [0.0f64; 3];
    let mut s_hi = [0.0f64; 3];
    let mut w_lo = 0.0f64;
    let mut w_hi = 0.0f64;
    let mut min_proj = f64::INFINITY;
    let mut max_proj = f64::NEG_INFINITY;
    let mut min_p = far0;
    let mut max_p = far0;

    for p in 0..16 {
        let wp = f64::from(weights.w[p]);
        if wp == 0.0 {
            continue;
        }
        let r = f64::from(block.r[p]);
        let g = f64::from(block.g[p]);
        let b = f64::from(block.b[p]);
        let proj = (r - mr) * ax[0] + (g - mg) * ax[1] + (b - mb) * ax[2];
        if proj < min_proj {
            min_proj = proj;
            min_p = p;
        }
        if proj > max_proj {
            max_proj = proj;
            max_p = p;
        }
        if proj <= 0.0 {
            s_lo[0] += wp * r;
            s_lo[1] += wp * g;
            s_lo[2] += wp * b;
            w_lo += wp;
        } else {
            s_hi[0] += wp * r;
            s_hi[1] += wp * g;
            s_hi[2] += wp * b;
            w_hi += wp;
        }
    }

    let c0_pca = if w_lo > 0.0 {
        [s_lo[0] / w_lo, s_lo[1] / w_lo, s_lo[2] / w_lo]
    } else {
        [mr, mg, mb]
    };
    let c1_pca = if w_hi > 0.0 {
        [s_hi[0] / w_hi, s_hi[1] / w_hi, s_hi[2] / w_hi]
    } else {
        [mr, mg, mb]
    };
    let lloyd_iters = if effort >= 35 { 2 } else { 1 };
    let (qa, qb) = kmeans_2cluster_quant4(block, weights, c0_pca, c1_pca, lloyd_iters);
    seeds.push_unique(qa, qb);

    if effort < 16 {
        return seeds;
    }

    let mut far1 = far0;
    let mut far1_d = -1.0f64;
    let fr0 = f64::from(block.r[far0]);
    let fg0 = f64::from(block.g[far0]);
    let fb0 = f64::from(block.b[far0]);
    for p in 0..16 {
        if weights.w[p] == 0 {
            continue;
        }
        let dr = f64::from(block.r[p]) - fr0;
        let dg = f64::from(block.g[p]) - fg0;
        let db = f64::from(block.b[p]) - fb0;
        let d = wr * dr * dr + wg * dg * dg + wb * db * db;
        if d > far1_d {
            far1_d = d;
            far1 = p;
        }
    }
    let far0_rgb = [fr0, fg0, fb0];
    let far1_rgb = [
        f64::from(block.r[far1]),
        f64::from(block.g[far1]),
        f64::from(block.b[far1]),
    ];
    let (oa, ob) = kmeans_2cluster_quant4(block, weights, far0_rgb, far1_rgb, 1);
    seeds.push_unique(oa, ob);

    if effort < 35 {
        return seeds;
    }

    let mut lumas = [(0u32, 0usize); 16];
    let mut active = 0usize;
    for p in 0..16 {
        if weights.w[p] == 0 {
            continue;
        }
        let y = 2126u32 * u32::from(block.r[p])
            + 7152u32 * u32::from(block.g[p])
            + 722u32 * u32::from(block.b[p]);
        lumas[active] = (y, p);
        active += 1;
    }
    if active >= 2 {
        lumas[..active].sort_unstable_by_key(|&(y, _)| y);
        let mid = active / 2;
        let mut l0 = [0.0f64; 3];
        let mut l1 = [0.0f64; 3];
        let mut lw0 = 0.0f64;
        let mut lw1 = 0.0f64;
        for &(_, p) in &lumas[..mid] {
            let wp = f64::from(weights.w[p]);
            l0[0] += wp * f64::from(block.r[p]);
            l0[1] += wp * f64::from(block.g[p]);
            l0[2] += wp * f64::from(block.b[p]);
            lw0 += wp;
        }
        for &(_, p) in &lumas[mid..active] {
            let wp = f64::from(weights.w[p]);
            l1[0] += wp * f64::from(block.r[p]);
            l1[1] += wp * f64::from(block.g[p]);
            l1[2] += wp * f64::from(block.b[p]);
            lw1 += wp;
        }
        if lw0 > 0.0 && lw1 > 0.0 {
            let la = [
                quant4_i32((l0[0] / lw0).round() as i32),
                quant4_i32((l0[1] / lw0).round() as i32),
                quant4_i32((l0[2] / lw0).round() as i32),
            ];
            let lb = [
                quant4_i32((l1[0] / lw1).round() as i32),
                quant4_i32((l1[1] / lw1).round() as i32),
                quant4_i32((l1[2] / lw1).round() as i32),
            ];
            seeds.push_unique(la, lb);
        }
    }

    if effort >= 60 {
        let ea = [
            QUANT4[block.r[min_p] as usize],
            QUANT4[block.g[min_p] as usize],
            QUANT4[block.b[min_p] as usize],
        ];
        let eb = [
            QUANT4[block.r[max_p] as usize],
            QUANT4[block.g[max_p] as usize],
            QUANT4[block.b[max_p] as usize],
        ];
        seeds.push_unique(ea, eb);
    }

    seeds
}

#[inline]
fn eval_palette4_mode<S: RgbScorer, const PUNCHTHROUGH: bool>(
    scorer: &S,
    block: &Block4x4,
    weights: &BlockWeights,
    pal: Palette4Soa,
    bound: u64,
) -> (u64, [u8; 16]) {
    if PUNCHTHROUGH {
        scorer.eval_palette4_punchthrough(block, weights, pal, bound)
    } else {
        scorer.eval_palette4(block, weights, pal, bound)
    }
}

#[inline]
fn t_mode_palette(c1: [u8; 3], c2: [u8; 3], da: usize) -> Palette4Soa {
    let d = ETC2_DIST[da];
    let r1 = i32::from(ext4(c1[0]));
    let g1 = i32::from(ext4(c1[1]));
    let b1 = i32::from(ext4(c1[2]));
    let r2 = i32::from(ext4(c2[0]));
    let g2 = i32::from(ext4(c2[1]));
    let b2 = i32::from(ext4(c2[2]));
    Palette4Soa {
        pr: [r1, (r2 + d).min(255), r2, (r2 - d).max(0)],
        pg: [g1, (g2 + d).min(255), g2, (g2 - d).max(0)],
        pb: [b1, (b2 + d).min(255), b2, (b2 - d).max(0)],
    }
}

#[inline]
fn h_mode_palette(c1: [u8; 3], c2: [u8; 3], da: usize) -> Palette4Soa {
    let d = ETC2_DIST[da];
    let r1 = i32::from(ext4(c1[0]));
    let g1 = i32::from(ext4(c1[1]));
    let b1 = i32::from(ext4(c1[2]));
    let r2 = i32::from(ext4(c2[0]));
    let g2 = i32::from(ext4(c2[1]));
    let b2 = i32::from(ext4(c2[2]));
    Palette4Soa {
        pr: [
            (r1 + d).min(255),
            (r1 - d).max(0),
            (r2 + d).min(255),
            (r2 - d).max(0),
        ],
        pg: [
            (g1 + d).min(255),
            (g1 - d).max(0),
            (g2 + d).min(255),
            (g2 - d).max(0),
        ],
        pb: [
            (b1 + d).min(255),
            (b1 - d).max(0),
            (b2 + d).min(255),
            (b2 - d).max(0),
        ],
    }
}

#[derive(Clone, Copy)]
struct ThCandidate {
    c1: [u8; 3],
    c2: [u8; 3],
    da: u8,
    err: u64,
    ci: [u8; 16],
}

fn insert_top_k(top: &mut [ThCandidate; 4], k_max: usize, cand: ThCandidate) {
    if cand.err >= top[k_max - 1].err {
        return;
    }
    for idx in 0..k_max {
        if top[idx].err != u64::MAX && top[idx].c1 == cand.c1 && top[idx].c2 == cand.c2 {
            if cand.err < top[idx].err {
                top[idx] = cand;
                let mut i = idx;
                while i > 0 && top[i].err < top[i - 1].err {
                    top.swap(i, i - 1);
                    i -= 1;
                }
            }
            return;
        }
    }
    top[k_max - 1] = cand;
    let mut i = k_max - 1;
    while i > 0 && top[i].err < top[i - 1].err {
        top.swap(i, i - 1);
        i -= 1;
    }
}

fn encode_t_mode<S: RgbScorer, const PUNCHTHROUGH: bool>(
    scorer: &S,
    block: &Block4x4,
    weights: &BlockWeights,
    seeds: &SeedPairs,
    effort: u8,
    upper_bound: u64,
) -> Option<([u8; 8], u64)> {
    let top_k = match effort {
        0..=34 => 1,
        35..=59 => 2,
        60..=84 => 3,
        _ => 4,
    };

    let seed_bound = upper_bound.saturating_add(upper_bound >> 1);
    let empty = ThCandidate {
        c1: [0; 3],
        c2: [0; 3],
        da: 0,
        err: u64::MAX,
        ci: [0; 16],
    };
    let mut top = [empty; 4];

    for &(a, b) in seeds.as_slice() {
        let orientations: &[([u8; 3], [u8; 3])] =
            if a == b { &[(a, b)] } else { &[(a, b), (b, a)] };
        for &(c1, c2) in orientations {
            for da in 0..8usize {
                let pal = t_mode_palette(c1, c2, da);
                let bound = top[top_k - 1].err.min(seed_bound);
                let (err, ci) =
                    eval_palette4_mode::<S, PUNCHTHROUGH>(scorer, block, weights, pal, bound);
                if err < bound {
                    insert_top_k(
                        &mut top,
                        top_k,
                        ThCandidate {
                            c1,
                            c2,
                            da: da as u8,
                            err,
                            ci,
                        },
                    );
                    if err == 0 {
                        return Some((
                            pack_t_mode_with_opaque(c1, c2, da as u8, pack_lo(&ci), !PUNCHTHROUGH),
                            0,
                        ));
                    }
                }
            }
        }
    }

    if top[0].err == u64::MAX {
        return None;
    }

    let mut best_err = upper_bound;
    let mut best_cand: Option<ThCandidate> = None;
    if top[0].err < best_err {
        best_err = top[0].err;
        best_cand = Some(top[0]);
    }
    if effort < 16 {
        return best_cand.map(|b| {
            (
                pack_t_mode_with_opaque(b.c1, b.c2, b.da, pack_lo(&b.ci), !PUNCHTHROUGH),
                b.err,
            )
        });
    }

    let refit_iters = if effort >= 35 { 2 } else { 1 };
    let polish_passes = match effort {
        0..=34 => 0,
        35..=59 => 1,
        60..=84 => 2,
        _ => 3,
    };

    for cand in top.iter_mut().take(top_k) {
        if cand.err == u64::MAX {
            continue;
        }
        for _ in 0..refit_iters {
            let d = ETC2_DIST[usize::from(cand.da)];
            let mut s1 = [0i32; 3];
            let mut w1 = 0u32;
            let mut s2 = [0i32; 3];
            let mut w2 = 0u32;
            for p in 0..16 {
                let wp = u32::from(weights.w[p]);
                if wp == 0 {
                    continue;
                }
                let wi = wp as i32;
                let r = i32::from(block.r[p]);
                let g = i32::from(block.g[p]);
                let b = i32::from(block.b[p]);
                match cand.ci[p] {
                    0 => {
                        s1[0] += wi * r;
                        s1[1] += wi * g;
                        s1[2] += wi * b;
                        w1 += wp;
                    }
                    1 => {
                        s2[0] += wi * (r - d);
                        s2[1] += wi * (g - d);
                        s2[2] += wi * (b - d);
                        w2 += wp;
                    }
                    2 => {
                        s2[0] += wi * r;
                        s2[1] += wi * g;
                        s2[2] += wi * b;
                        w2 += wp;
                    }
                    _ => {
                        s2[0] += wi * (r + d);
                        s2[1] += wi * (g + d);
                        s2[2] += wi * (b + d);
                        w2 += wp;
                    }
                }
            }

            let nc1 = if w1 > 0 {
                let iw = 1.0 / f64::from(w1);
                [
                    quant4_i32((f64::from(s1[0]) * iw).round() as i32),
                    quant4_i32((f64::from(s1[1]) * iw).round() as i32),
                    quant4_i32((f64::from(s1[2]) * iw).round() as i32),
                ]
            } else {
                cand.c1
            };
            let nc2 = if w2 > 0 {
                let iw = 1.0 / f64::from(w2);
                [
                    quant4_i32((f64::from(s2[0]) * iw).round() as i32),
                    quant4_i32((f64::from(s2[1]) * iw).round() as i32),
                    quant4_i32((f64::from(s2[2]) * iw).round() as i32),
                ]
            } else {
                cand.c2
            };

            if nc1 == cand.c1 && nc2 == cand.c2 {
                break;
            }

            let mut moved = false;
            for da in 0..8usize {
                let pal = t_mode_palette(nc1, nc2, da);
                let (e, ci) =
                    eval_palette4_mode::<S, PUNCHTHROUGH>(scorer, block, weights, pal, cand.err);
                if e < cand.err {
                    cand.c1 = nc1;
                    cand.c2 = nc2;
                    cand.da = da as u8;
                    cand.err = e;
                    cand.ci = ci;
                    moved = true;
                }
            }
            if !moved || cand.err == 0 {
                break;
            }
        }

        for _ in 0..polish_passes {
            if cand.err == 0 {
                break;
            }
            let mut improved = false;
            for which in 0..2 {
                for ch in 0..3 {
                    let orig = if which == 0 { cand.c1[ch] } else { cand.c2[ch] };
                    for step in [-1i32, 1i32] {
                        let nv = i32::from(orig) + step;
                        if !(0..=15).contains(&nv) {
                            continue;
                        }
                        let mut nc1 = cand.c1;
                        let mut nc2 = cand.c2;
                        if which == 0 {
                            nc1[ch] = nv as u8;
                        } else {
                            nc2[ch] = nv as u8;
                        }
                        let pal = t_mode_palette(nc1, nc2, usize::from(cand.da));
                        let (e, ci) = eval_palette4_mode::<S, PUNCHTHROUGH>(
                            scorer, block, weights, pal, cand.err,
                        );
                        if e < cand.err {
                            cand.c1 = nc1;
                            cand.c2 = nc2;
                            cand.err = e;
                            cand.ci = ci;
                            improved = true;
                            break;
                        }
                    }
                }
            }
            if improved && effort >= 60 {
                for da in 0..8usize {
                    let pal = t_mode_palette(cand.c1, cand.c2, da);
                    let (e, ci) = eval_palette4_mode::<S, PUNCHTHROUGH>(
                        scorer, block, weights, pal, cand.err,
                    );
                    if e < cand.err {
                        cand.da = da as u8;
                        cand.err = e;
                        cand.ci = ci;
                    }
                }
            }
            if !improved {
                break;
            }
        }

        if cand.err < best_err {
            best_err = cand.err;
            best_cand = Some(*cand);
            if best_err == 0 {
                break;
            }
        }
    }

    best_cand.map(|b| {
        (
            pack_t_mode_with_opaque(b.c1, b.c2, b.da, pack_lo(&b.ci), !PUNCHTHROUGH),
            b.err,
        )
    })
}

#[inline]
fn h_da_valid<const PUNCHTHROUGH: bool>(c1: [u8; 3], c2: [u8; 3], da: usize) -> bool {
    if PUNCHTHROUGH {
        (da & 1) == usize::from(color4_key(c1) >= color4_key(c2))
    } else {
        c1 != c2 || (da & 1) == 1
    }
}

#[inline]
fn pack_h_mode_for<const PUNCHTHROUGH: bool>(
    c1: [u8; 3],
    c2: [u8; 3],
    da: u8,
    lo: u32,
) -> Option<[u8; 8]> {
    if PUNCHTHROUGH {
        pack_h_mode_punchthrough(c1, c2, da, lo)
    } else {
        pack_h_mode(c1, c2, da, lo)
    }
}

fn encode_h_mode<S: RgbScorer, const PUNCHTHROUGH: bool>(
    scorer: &S,
    block: &Block4x4,
    weights: &BlockWeights,
    seeds: &SeedPairs,
    effort: u8,
    upper_bound: u64,
) -> Option<([u8; 8], u64)> {
    let top_k = match effort {
        0..=34 => 1,
        35..=59 => 2,
        60..=84 => 3,
        _ => 4,
    };

    let seed_bound = upper_bound.saturating_add(upper_bound >> 1);
    let empty = ThCandidate {
        c1: [0; 3],
        c2: [0; 3],
        da: 1,
        err: u64::MAX,
        ci: [0; 16],
    };
    let mut top = [empty; 4];

    for &(a, b) in seeds.as_slice() {
        // Under punch-through (opaque = 0), slot 2 (c2 + d) is transparent while slots 0,1 use c1
        // and slot 3 uses c2 - d, so (c1, c2) is NOT symmetric under swap and BOTH orientations
        // must be searched!
        let orientations: &[([u8; 3], [u8; 3])] = if PUNCHTHROUGH && a != b {
            &[(a, b), (b, a)]
        } else {
            &[(a, b)]
        };

        for &(c1, c2) in orientations {
            for da in 0..8usize {
                if !h_da_valid::<PUNCHTHROUGH>(c1, c2, da) {
                    continue;
                }
                let pal = h_mode_palette(c1, c2, da);
                let bound = top[top_k - 1].err.min(seed_bound);
                let (err, ci) =
                    eval_palette4_mode::<S, PUNCHTHROUGH>(scorer, block, weights, pal, bound);
                if err < bound {
                    insert_top_k(
                        &mut top,
                        top_k,
                        ThCandidate {
                            c1,
                            c2,
                            da: da as u8,
                            err,
                            ci,
                        },
                    );
                    if err == 0 {
                        return pack_h_mode_for::<PUNCHTHROUGH>(c1, c2, da as u8, pack_lo(&ci))
                            .map(|bytes| (bytes, 0));
                    }
                }
            }
        }
    }

    if top[0].err == u64::MAX {
        return None;
    }

    let mut best_err = upper_bound;
    let mut best_cand: Option<ThCandidate> = None;
    if top[0].err < best_err {
        best_err = top[0].err;
        best_cand = Some(top[0]);
    }
    if effort < 16 {
        return best_cand.and_then(|b| {
            pack_h_mode_for::<PUNCHTHROUGH>(b.c1, b.c2, b.da, pack_lo(&b.ci)).map(|p| (p, b.err))
        });
    }

    let refit_iters = if effort >= 35 { 2 } else { 1 };
    let polish_passes = match effort {
        0..=34 => 0,
        35..=59 => 1,
        60..=84 => 2,
        _ => 3,
    };

    for cand in top.iter_mut().take(top_k) {
        if cand.err == u64::MAX {
            continue;
        }
        for _ in 0..refit_iters {
            let d = ETC2_DIST[usize::from(cand.da)];
            let mut s1 = [0i32; 3];
            let mut w1 = 0u32;
            let mut s2 = [0i32; 3];
            let mut w2 = 0u32;
            for p in 0..16 {
                let wp = u32::from(weights.w[p]);
                if wp == 0 {
                    continue;
                }
                let wi = wp as i32;
                let r = i32::from(block.r[p]);
                let g = i32::from(block.g[p]);
                let b = i32::from(block.b[p]);
                match cand.ci[p] {
                    0 => {
                        s1[0] += wi * (r - d);
                        s1[1] += wi * (g - d);
                        s1[2] += wi * (b - d);
                        w1 += wp;
                    }
                    1 => {
                        s1[0] += wi * (r + d);
                        s1[1] += wi * (g + d);
                        s1[2] += wi * (b + d);
                        w1 += wp;
                    }
                    2 => {
                        s2[0] += wi * (r - d);
                        s2[1] += wi * (g - d);
                        s2[2] += wi * (b - d);
                        w2 += wp;
                    }
                    _ => {
                        s2[0] += wi * (r + d);
                        s2[1] += wi * (g + d);
                        s2[2] += wi * (b + d);
                        w2 += wp;
                    }
                }
            }

            let nc1 = if w1 > 0 {
                let iw = 1.0 / f64::from(w1);
                [
                    quant4_i32((f64::from(s1[0]) * iw).round() as i32),
                    quant4_i32((f64::from(s1[1]) * iw).round() as i32),
                    quant4_i32((f64::from(s1[2]) * iw).round() as i32),
                ]
            } else {
                cand.c1
            };
            let nc2 = if w2 > 0 {
                let iw = 1.0 / f64::from(w2);
                [
                    quant4_i32((f64::from(s2[0]) * iw).round() as i32),
                    quant4_i32((f64::from(s2[1]) * iw).round() as i32),
                    quant4_i32((f64::from(s2[2]) * iw).round() as i32),
                ]
            } else {
                cand.c2
            };

            if nc1 == cand.c1 && nc2 == cand.c2 {
                break;
            }

            let mut moved = false;
            for da in 0..8usize {
                if !h_da_valid::<PUNCHTHROUGH>(nc1, nc2, da) {
                    continue;
                }
                let pal = h_mode_palette(nc1, nc2, da);
                let (e, ci) =
                    eval_palette4_mode::<S, PUNCHTHROUGH>(scorer, block, weights, pal, cand.err);
                if e < cand.err {
                    cand.c1 = nc1;
                    cand.c2 = nc2;
                    cand.da = da as u8;
                    cand.err = e;
                    cand.ci = ci;
                    moved = true;
                }
            }
            if !moved || cand.err == 0 {
                break;
            }
        }

        for _ in 0..polish_passes {
            if cand.err == 0 {
                break;
            }
            let mut improved = false;
            for which in 0..2 {
                for ch in 0..3 {
                    let orig = if which == 0 { cand.c1[ch] } else { cand.c2[ch] };
                    for step in [-1i32, 1i32] {
                        let nv = i32::from(orig) + step;
                        if !(0..=15).contains(&nv) {
                            continue;
                        }
                        let mut nc1 = cand.c1;
                        let mut nc2 = cand.c2;
                        if which == 0 {
                            nc1[ch] = nv as u8;
                        } else {
                            nc2[ch] = nv as u8;
                        }
                        if !h_da_valid::<PUNCHTHROUGH>(nc1, nc2, usize::from(cand.da)) {
                            continue;
                        }
                        let pal = h_mode_palette(nc1, nc2, usize::from(cand.da));
                        let (e, ci) = eval_palette4_mode::<S, PUNCHTHROUGH>(
                            scorer, block, weights, pal, cand.err,
                        );
                        if e < cand.err {
                            cand.c1 = nc1;
                            cand.c2 = nc2;
                            cand.err = e;
                            cand.ci = ci;
                            improved = true;
                            break;
                        }
                    }
                }
            }
            if improved && effort >= 60 {
                for da in 0..8usize {
                    if !h_da_valid::<PUNCHTHROUGH>(cand.c1, cand.c2, da) {
                        continue;
                    }
                    let pal = h_mode_palette(cand.c1, cand.c2, da);
                    let (e, ci) = eval_palette4_mode::<S, PUNCHTHROUGH>(
                        scorer, block, weights, pal, cand.err,
                    );
                    if e < cand.err {
                        cand.da = da as u8;
                        cand.err = e;
                        cand.ci = ci;
                    }
                }
            }
            if !improved {
                break;
            }
        }

        if cand.err < best_err {
            best_err = cand.err;
            best_cand = Some(*cand);
            if best_err == 0 {
                break;
            }
        }
    }

    best_cand.and_then(|b| {
        pack_h_mode_for::<PUNCHTHROUGH>(b.c1, b.c2, b.da, pack_lo(&b.ci)).map(|p| (p, b.err))
    })
}

// ============================================================================
// Top-Level Format-Specific RGB Block Dispatch
// ============================================================================

fn encode_rgb_with_scorer<S: RgbScorer>(
    scorer: &S,
    block: &Block4x4,
    weights: &BlockWeights,
    format: TextureFormat,
    effort: u8,
) -> ([u8; 8], RgbMode, bool) {
    // 1. ETC1: strictly Individual + Differential only (never Planar, T, or H).
    if matches!(format, TextureFormat::Etc1) {
        if let Some(rgb) = block.solid_weighted_rgb(weights) {
            let (bytes, mode, _err) = encode_solid_rgb(scorer, block, weights, rgb, false);
            return (bytes, mode, true);
        }

        let mut best_bytes = [0u8; 8];
        let mut best_err = u64::MAX;
        let mut best_mode = RgbMode::Differential;

        if let Some((diff_bytes, diff_err)) =
            encode_differential::<S, false>(scorer, block, weights, effort)
        {
            best_bytes = diff_bytes;
            best_err = diff_err;
            best_mode = RgbMode::Differential;
            if best_err == 0 {
                return (best_bytes, best_mode, false);
            }
        }

        if let Some((ind_bytes, ind_err)) =
            encode_individual(scorer, block, weights, effort, best_err)
        {
            best_bytes = ind_bytes;
            best_mode = RgbMode::Individual;
            let _ = ind_err;
        }

        return (best_bytes, best_mode, false);
    }

    // 2. OpenGL ES 3.0 §C.2.3 Punch-Through Alpha (RGB8A1 / SRGB8A1).
    if format.is_punchthrough_alpha() {
        let opaque_count = block.a.iter().filter(|&&a| a >= 128).count();

        // All 16 transparent -> O(1) Differential opaque = 0, hi = 0, lo = 0xFFFF_0000 (ci = [2; 16]).
        if opaque_count == 0 {
            return (to_be_pair(0, 0xFFFF_0000), RgbMode::Differential, true);
        }

        // All 16 opaque -> opaque = 1, search Planar, Differential, T, H (NEVER Individual!).
        if opaque_count == 16 {
            if let Some(rgb) = block.solid_weighted_rgb(weights) {
                let (bytes, mode, _err) = encode_solid_rgb(scorer, block, weights, rgb, true);
                return (bytes, mode, true);
            }

            let (mut best_bytes, mut best_err) = encode_planar(scorer, block, weights, effort);
            let mut best_mode = RgbMode::Planar;
            if best_err == 0 {
                return (best_bytes, best_mode, false);
            }

            if let Some((diff_bytes, diff_err)) =
                encode_differential::<S, false>(scorer, block, weights, effort)
                && diff_err < best_err
            {
                best_err = diff_err;
                best_bytes = diff_bytes;
                best_mode = RgbMode::Differential;
                if best_err == 0 {
                    return (best_bytes, best_mode, false);
                }
            }

            let seeds = compute_cluster_seeds(block, weights, effort);

            if let Some((t_bytes, t_err)) =
                encode_t_mode::<S, false>(scorer, block, weights, &seeds, effort, best_err)
            {
                best_err = t_err;
                best_bytes = t_bytes;
                best_mode = RgbMode::T;
                if best_err == 0 {
                    return (best_bytes, best_mode, false);
                }
            }

            if let Some((h_bytes, _h_err)) =
                encode_h_mode::<S, false>(scorer, block, weights, &seeds, effort, best_err)
            {
                best_bytes = h_bytes;
                best_mode = RgbMode::H;
            }

            return (best_bytes, best_mode, false);
        }

        // Mixed (1..=15 opaque) -> opaque = 0, search Differential, T, H (NEVER Individual or Planar!).
        if let Some(rgb) = block.solid_weighted_rgb(weights) {
            let (bytes, mode, _err) = encode_solid_rgb_punchthrough(scorer, block, weights, rgb);
            return (bytes, mode, true);
        }

        let mut best_bytes = to_be_pair(0, 0xFFFF_0000);
        let mut best_err = u64::MAX;
        let mut best_mode = RgbMode::Differential;

        if let Some((diff_bytes, diff_err)) =
            encode_differential::<S, true>(scorer, block, weights, effort)
        {
            best_err = diff_err;
            best_bytes = diff_bytes;
            best_mode = RgbMode::Differential;
            if best_err == 0 {
                return (best_bytes, best_mode, false);
            }
        }

        let seeds = compute_cluster_seeds(block, weights, effort);

        if let Some((t_bytes, t_err)) =
            encode_t_mode::<S, true>(scorer, block, weights, &seeds, effort, best_err)
        {
            best_err = t_err;
            best_bytes = t_bytes;
            best_mode = RgbMode::T;
            if best_err == 0 {
                return (best_bytes, best_mode, false);
            }
        }

        if let Some((h_bytes, _h_err)) =
            encode_h_mode::<S, true>(scorer, block, weights, &seeds, effort, best_err)
        {
            best_bytes = h_bytes;
            best_mode = RgbMode::H;
        }

        return (best_bytes, best_mode, false);
    }

    // 3. Standard 5-mode ETC2 RGB (RGB8, SRGB8, RGBA8, SRGBA8).
    if let Some(rgb) = block.solid_weighted_rgb(weights) {
        let (bytes, mode, _err) = encode_solid_rgb(scorer, block, weights, rgb, true);
        return (bytes, mode, true);
    }

    if weights.all_zero_alpha {
        let (bytes, _) = encode_planar(scorer, block, weights, 0);
        return (bytes, RgbMode::Planar, false);
    }

    let (mut best_bytes, mut best_err) = encode_planar(scorer, block, weights, effort);
    let mut best_mode = RgbMode::Planar;
    if best_err == 0 {
        return (best_bytes, best_mode, false);
    }

    if let Some((diff_bytes, diff_err)) =
        encode_differential::<S, false>(scorer, block, weights, effort)
        && diff_err < best_err
    {
        best_err = diff_err;
        best_bytes = diff_bytes;
        best_mode = RgbMode::Differential;
        if best_err == 0 {
            return (best_bytes, best_mode, false);
        }
    }

    if let Some((ind_bytes, ind_err)) = encode_individual(scorer, block, weights, effort, best_err)
    {
        best_err = ind_err;
        best_bytes = ind_bytes;
        best_mode = RgbMode::Individual;
        if best_err == 0 {
            return (best_bytes, best_mode, false);
        }
    }

    let seeds = compute_cluster_seeds(block, weights, effort);

    if let Some((t_bytes, t_err)) =
        encode_t_mode::<S, false>(scorer, block, weights, &seeds, effort, best_err)
    {
        best_err = t_err;
        best_bytes = t_bytes;
        best_mode = RgbMode::T;
        if best_err == 0 {
            return (best_bytes, best_mode, false);
        }
    }

    if let Some((h_bytes, _h_err)) =
        encode_h_mode::<S, false>(scorer, block, weights, &seeds, effort, best_err)
    {
        best_bytes = h_bytes;
        best_mode = RgbMode::H;
    }

    (best_bytes, best_mode, false)
}

/// Encodes the 8-byte ETC1/ETC2 RGB block for `format` under `metric` and `effort`,
/// returning `(encoded_bytes, chosen_mode, was_solid_rgb)`.
#[must_use]
pub(crate) fn encode_rgb_for_format(
    block: &Block4x4,
    weights: &BlockWeights,
    format: TextureFormat,
    metric: ErrorMetric,
    effort: u8,
) -> ([u8; 8], RgbMode, bool) {
    if matches!(metric, ErrorMetric::NormalXyz) {
        let scorer = NormalXyzScorer::new(block);
        encode_rgb_with_scorer(&scorer, block, weights, format, effort)
    } else if format.is_srgb() {
        let scorer = SrgbLin14Scorer::new(block);
        encode_rgb_with_scorer(&scorer, block, weights, format, effort)
    } else {
        encode_rgb_with_scorer(&LinearU8Scorer, block, weights, format, effort)
    }
}
