//! OpenGL ES 3.0 EAC 8-bit unsigned alpha and 11-bit unsigned/signed R11/RG11 encoders.

/// OpenGL ES 3.0 EAC modifier tables (Table C.12), indexed by `[table][code]`.
pub(crate) const EAC_MOD: [[i32; 8]; 16] = [
    [-3, -6, -9, -15, 2, 5, 8, 14],
    [-3, -7, -10, -13, 2, 6, 9, 12],
    [-2, -5, -8, -13, 1, 4, 7, 12],
    [-2, -4, -6, -13, 1, 3, 5, 12],
    [-3, -6, -8, -12, 2, 5, 7, 11],
    [-3, -7, -9, -11, 2, 6, 8, 10],
    [-4, -7, -8, -11, 3, 6, 7, 10],
    [-3, -5, -8, -11, 2, 4, 7, 10],
    [-2, -6, -8, -10, 1, 5, 7, 9],
    [-2, -5, -8, -10, 1, 4, 7, 9],
    [-2, -4, -8, -10, 1, 3, 7, 9],
    [-2, -5, -7, -10, 1, 4, 6, 9],
    [-2, -3, -6, -10, 1, 2, 5, 9],
    [-1, -2, -3, -10, 0, 1, 2, 9],
    [-4, -6, -8, -9, 3, 5, 7, 8],
    [-3, -5, -7, -9, 2, 4, 6, 8],
];

/// Every EAC table's modifier values are strictly ascending in code order `[3, 2, 1, 0, 4, 5, 6, 7]`.
const SORTED_TO_CODE: [u8; 8] = [3, 2, 1, 0, 4, 5, 6, 7];

/// Pre-sorted ascending modifier values for each of the 16 EAC tables.
const SORTED_MODS: [[i32; 8]; 16] = {
    let mut out = [[0i32; 8]; 16];
    let mut t = 0;
    while t < 16 {
        let mut k = 0;
        while k < 8 {
            out[t][k] = EAC_MOD[t][SORTED_TO_CODE[k] as usize];
            k += 1;
        }
        t += 1;
    }
    out
};

/// Fast-tier subset of diverse EAC tables when `effort < 16`.
const FAST_TABLES: [usize; 4] = [0, 6, 11, 13];

/// Packs `(base, mult, tbl, codes)` into an 8-byte EAC block.
///
/// `codes` are in column-major order (`p = x * 4 + y`), each in `0..8`.
#[inline]
fn pack_eac(base: u8, mult: u8, tbl: u8, codes: &[u8; 16]) -> [u8; 8] {
    let mut idx48: u64 = 0;
    for (p, &code) in codes.iter().enumerate() {
        idx48 |= u64::from(code & 7) << (45 - 3 * p);
    }
    [
        base,
        ((mult & 0xF) << 4) | (tbl & 0xF),
        ((idx48 >> 40) & 0xFF) as u8,
        ((idx48 >> 32) & 0xFF) as u8,
        ((idx48 >> 24) & 0xFF) as u8,
        ((idx48 >> 16) & 0xFF) as u8,
        ((idx48 >> 8) & 0xFF) as u8,
        (idx48 & 0xFF) as u8,
    ]
}

/// Evaluates a single `(base, mult, tbl)` candidate using exact branchless sorted-midpoint lookup.
///
/// Returns `(sse, sorted_indices)`.
#[inline]
fn eval_eac_candidate(alphas: &[i32; 16], base: i32, mult: i32, tbl: usize) -> (u32, [u8; 16]) {
    let mods = &SORTED_MODS[tbl];
    let mut vals = [0i32; 8];
    for k in 0..8 {
        vals[k] = (base + mods[k] * mult).clamp(0, 255);
    }

    // vals[0] <= vals[1] <= ... <= vals[7], so doubled midpoints are non-decreasing.
    let m0 = vals[0] + vals[1];
    let m1 = vals[1] + vals[2];
    let m2 = vals[2] + vals[3];
    let m3 = vals[3] + vals[4];
    let m4 = vals[4] + vals[5];
    let m5 = vals[5] + vals[6];
    let m6 = vals[6] + vals[7];

    let mut sse = 0u32;
    let mut rank_idx = [0u8; 16];
    for p in 0..16 {
        let a = alphas[p];
        let a2 = a + a;
        let idx = usize::from(a2 > m0)
            + usize::from(a2 > m1)
            + usize::from(a2 > m2)
            + usize::from(a2 > m3)
            + usize::from(a2 > m4)
            + usize::from(a2 > m5)
            + usize::from(a2 > m6);
        rank_idx[p] = idx as u8;
        let d = a - vals[idx];
        sse += (d * d) as u32;
    }

    (sse, rank_idx)
}

/// Refits `base` in least-squares sense given assigned sorted indices, ignoring pixels
/// that are already clamped to exact zero error (`a == 0 && raw <= 0` or `a == 255 && raw >= 255`).
#[inline]
fn refit_base(alphas: &[i32; 16], base: i32, mult: i32, tbl: usize, rank_idx: &[u8; 16]) -> i32 {
    let mods = &SORTED_MODS[tbl];
    let mut sum = 0i32;
    let mut count = 0i32;
    for p in 0..16 {
        let a = alphas[p];
        let delta = mods[usize::from(rank_idx[p])] * mult;
        let raw = base + delta;
        if (a == 0 && raw <= 0) || (a == 255 && raw >= 255) {
            continue;
        }
        sum += a - delta;
        count += 1;
    }
    if count == 0 {
        return base;
    }
    // Rounded integer division for signed numerator and positive denominator.
    let half = count / 2;
    let avg = if sum >= 0 {
        (sum + half) / count
    } else {
        (sum - half) / count
    };
    avg.clamp(0, 255)
}

struct EacBest {
    err: u32,
    base: u8,
    mult: u8,
    tbl: u8,
    ranks: [u8; 16],
}

impl EacBest {
    #[inline]
    fn record(&mut self, err: u32, base: i32, mult: i32, tbl: usize, ranks: [u8; 16]) {
        if err < self.err {
            self.err = err;
            self.base = base as u8;
            self.mult = mult as u8;
            self.tbl = tbl as u8;
            self.ranks = ranks;
        }
    }

    #[inline]
    fn try_base(&mut self, alphas: &[i32; 16], base: i32, mult: i32, tbl: usize) -> u32 {
        let (err, ranks) = eval_eac_candidate(alphas, base, mult, tbl);
        self.record(err, base, mult, tbl, ranks);
        err
    }
}

/// Encodes 16 column-major alpha values into an 8-byte EAC block.
///
/// Returns `(encoded_block, was_constant_alpha)`.
#[must_use]
pub(crate) fn encode_eac_alpha(alpha_u8: &[u8; 16], effort: u8) -> ([u8; 8], bool) {
    let a0 = alpha_u8[0];
    let mut a_min = i32::from(a0);
    let mut a_max = i32::from(a0);
    let mut alphas = [0i32; 16];
    for p in 0..16 {
        let v = i32::from(alpha_u8[p]);
        alphas[p] = v;
        if v < a_min {
            a_min = v;
        }
        if v > a_max {
            a_max = v;
        }
    }

    // Fast path for constant alpha: mult = 0, tbl = 13, codes = [4; 16] (mod 0 -> exact base).
    if a_min == a_max {
        return (pack_eac(a0, 0, 13, &[4; 16]), true);
    }

    let a_span = a_max - a_min;
    let has_clamp_edge = a_min == 0 || a_max == 255;

    let (mult_radius, base_polish, all_mults_when_clamped, exhaustive_mults): (
        i32,
        i32,
        bool,
        bool,
    ) = match effort {
        0..=15 => (1, 0, false, false),
        16..=34 => (1, 1, false, false),
        35..=59 => (2, 1, false, false),
        60..=84 => (4, 2, true, false),
        _ => (15, 3, true, true),
    };

    let tables: &[usize] = if effort < 16 {
        &FAST_TABLES
    } else {
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    };

    let mut best = EacBest {
        err: u32::MAX,
        base: a0,
        mult: 1,
        tbl: 11,
        ranks: [0u8; 16],
    };

    let eval_and_refine = |best: &mut EacBest, base_seed: i32, mult: i32, tbl: usize| {
        let mut cur_base = base_seed.clamp(0, 255);
        let (mut cur_err, mut cur_ranks) = eval_eac_candidate(&alphas, cur_base, mult, tbl);
        best.record(cur_err, cur_base, mult, tbl, cur_ranks);
        if best.err == 0 {
            return;
        }

        // Iterative Lloyd least-squares refit of `base` (handles clamped boundary reassignments).
        let max_refit = if effort >= 35 { 3 } else { 2 };
        for _ in 0..max_refit {
            let next_base = refit_base(&alphas, cur_base, mult, tbl, &cur_ranks);
            if next_base == cur_base {
                break;
            }
            let (next_err, next_ranks) = eval_eac_candidate(&alphas, next_base, mult, tbl);
            best.record(next_err, next_base, mult, tbl, next_ranks);
            if best.err == 0 {
                return;
            }
            if next_err < cur_err {
                cur_base = next_base;
                cur_err = next_err;
                cur_ranks = next_ranks;
            } else {
                break;
            }
        }

        // Local ±polish only when candidate is within striking distance of current best.
        if base_polish > 0 && cur_err <= best.err.saturating_add(best.err >> 2).max(64) {
            for delta in 1..=base_polish {
                if cur_base >= delta {
                    best.try_base(&alphas, cur_base - delta, mult, tbl);
                    if best.err == 0 {
                        return;
                    }
                }
                if cur_base + delta <= 255 {
                    best.try_base(&alphas, cur_base + delta, mult, tbl);
                    if best.err == 0 {
                        return;
                    }
                }
            }
        }
    };

    'outer: for &tbl in tables {
        let min_mod = SORTED_MODS[tbl][0];
        let max_mod = SORTED_MODS[tbl][7];
        let mod_span = max_mod - min_mod;

        let (m_lo, m_hi) = if exhaustive_mults || (all_mults_when_clamped && has_clamp_edge) {
            (1, 15)
        } else {
            let m_est = ((a_span + mod_span / 2) / mod_span).clamp(1, 15);
            let lo = (m_est - mult_radius).max(1);
            let extra_hi = if has_clamp_edge && effort >= 16 { 4 } else { 0 };
            let hi = (m_est + mult_radius + extra_hi).min(15);
            (lo, hi)
        };

        for mult in m_lo..=m_hi {
            // Centered initial base accounting for table asymmetry (min_mod + max_mod != 0).
            let b_lo = a_max - max_mod * mult;
            let b_hi = a_min - min_mod * mult;
            let base0 = i32::midpoint(b_lo, b_hi).clamp(0, 255);
            eval_and_refine(&mut best, base0, mult, tbl);
            if best.err == 0 {
                break 'outer;
            }

            // When palette range exceeds [a_min, a_max] on a clamped edge, explore slack
            // quarter-points so extreme pixels stay clamped while interior levels align tightly.
            if has_clamp_edge && effort >= 16 && (b_hi - b_lo) > 16 {
                let q_lo = i32::midpoint(b_lo, base0).clamp(0, 255);
                if q_lo != base0 {
                    eval_and_refine(&mut best, q_lo, mult, tbl);
                    if best.err == 0 {
                        break 'outer;
                    }
                }
                let q_hi = i32::midpoint(b_hi, base0).clamp(0, 255);
                if q_hi != base0 && q_hi != q_lo {
                    eval_and_refine(&mut best, q_hi, mult, tbl);
                    if best.err == 0 {
                        break 'outer;
                    }
                }
            }
        }

        // For hard alpha edges at medium effort, also check mult = 15 when not already covered.
        if has_clamp_edge && effort >= 35 && m_hi < 15 {
            let mult = 15;
            let b_lo = a_max - max_mod * mult;
            let b_hi = a_min - min_mod * mult;
            let base0 = i32::midpoint(b_lo, b_hi).clamp(0, 255);
            eval_and_refine(&mut best, base0, mult, tbl);
            if best.err == 0 {
                break 'outer;
            }
            if (b_hi - b_lo) > 16 {
                let q_lo = i32::midpoint(b_lo, base0).clamp(0, 255);
                if q_lo != base0 {
                    eval_and_refine(&mut best, q_lo, mult, tbl);
                    if best.err == 0 {
                        break 'outer;
                    }
                }
                let q_hi = i32::midpoint(b_hi, base0).clamp(0, 255);
                if q_hi != base0 && q_hi != q_lo {
                    eval_and_refine(&mut best, q_hi, mult, tbl);
                    if best.err == 0 {
                        break 'outer;
                    }
                }
            }
        }
    }

    // Extra ±2 polish on the overall winning (tbl, mult) for balanced effort.
    if (35..60).contains(&effort) && best.err > 0 {
        let base_c = i32::from(best.base);
        let mult_c = i32::from(best.mult);
        let tbl_c = usize::from(best.tbl);
        for delta in [-2, 2] {
            let cand = base_c + delta;
            if (0..=255).contains(&cand) {
                best.try_base(&alphas, cand, mult_c, tbl_c);
            }
        }
    }

    let mut codes = [0u8; 16];
    for p in 0..16 {
        codes[p] = SORTED_TO_CODE[usize::from(best.ranks[p])];
    }
    (pack_eac(best.base, best.mult, best.tbl, &codes), false)
}

// ============================================================================
// OpenGL ES 3.0 11-Bit Unsigned & Signed EAC Encoder (R11 / RG11)
// ============================================================================

/// Exact `(tbl, code)` pairs with `mult = 0` producing modifier `rem - 4` for `rem in 0..=7`.
const UNSIGNED_CONST_MOD: [(u8, u8); 8] = [
    (14, 0), // -4
    (13, 2), // -3
    (13, 1), // -2
    (13, 0), // -1
    (13, 4), //  0
    (13, 5), // +1
    (13, 6), // +2
    (14, 4), // +3
];

/// Exact `(tbl, code)` pairs with `mult = 0` producing modifier `rem` for `rem in -7..=+7`,
/// indexed by `(rem + 7) as usize`.
const SIGNED_CONST_MOD: [(u8, u8); 15] = [
    (15, 2), // -7
    (14, 1), // -6
    (15, 1), // -5
    (14, 0), // -4
    (13, 2), // -3
    (13, 1), // -2
    (13, 0), // -1
    (13, 4), //  0
    (13, 5), // +1
    (13, 6), // +2
    (14, 4), // +3
    (11, 5), // +4
    (14, 5), // +5
    (15, 6), // +6
    (14, 6), // +7
];

/// Rounded integer division by 8 for signed numerators.
#[inline]
const fn div_round_8(x: i32) -> i32 {
    if x >= 0 { (x + 4) / 8 } else { (x - 4) / 8 }
}

/// Range and bias constants distinguishing unsigned vs signed 11-bit EAC.
#[derive(Clone, Copy)]
struct R11Spec {
    val_min: i32,
    val_max: i32,
    base_min: i32,
    base_max: i32,
    offset: i32,
}

impl R11Spec {
    const UNSIGNED: Self = Self {
        val_min: 0,
        val_max: 2047,
        base_min: 0,
        base_max: 255,
        offset: 4,
    };

    const SIGNED: Self = Self {
        val_min: -1023,
        val_max: 1023,
        base_min: -127,
        base_max: 127,
        offset: 0,
    };
}

/// Evaluates an 11-bit EAC `(base, mult, tbl)` candidate using exact branchless sorted-midpoint lookup.
///
/// Provably overflow-free in `u64` under `overflow-checks = true` for `values in -1023..=2047`
/// and `weights <= 65536`.
#[inline]
fn eval_eac_r11_candidate(
    values: &[i32; 16],
    weights: Option<&[u32; 16]>,
    base: i32,
    mult: i32,
    tbl: usize,
    spec: R11Spec,
) -> (u64, [u8; 16]) {
    let mods = &SORTED_MODS[tbl];
    let step = if mult == 0 { 1 } else { mult * 8 };
    let center = base * 8 + spec.offset;

    let mut vals = [0i32; 8];
    for k in 0..8 {
        vals[k] = (center + mods[k] * step).clamp(spec.val_min, spec.val_max);
    }

    let m0 = vals[0] + vals[1];
    let m1 = vals[1] + vals[2];
    let m2 = vals[2] + vals[3];
    let m3 = vals[3] + vals[4];
    let m4 = vals[4] + vals[5];
    let m5 = vals[5] + vals[6];
    let m6 = vals[6] + vals[7];

    let mut rank_idx = [0u8; 16];
    let sse = match weights {
        None => {
            // Unweighted 11-bit SSE: max 16 * 2047^2 = 67_043_344 << u32::MAX.
            let mut sse_u32 = 0u32;
            for p in 0..16 {
                let v = values[p];
                let v2 = v + v;
                let idx = usize::from(v2 > m0)
                    + usize::from(v2 > m1)
                    + usize::from(v2 > m2)
                    + usize::from(v2 > m3)
                    + usize::from(v2 > m4)
                    + usize::from(v2 > m5)
                    + usize::from(v2 > m6);
                rank_idx[p] = idx as u8;
                let d = v - vals[idx];
                sse_u32 += (d * d) as u32;
            }
            u64::from(sse_u32)
        }
        Some(w) => {
            let mut sse_u64 = 0u64;
            for p in 0..16 {
                let v = values[p];
                let v2 = v + v;
                let idx = usize::from(v2 > m0)
                    + usize::from(v2 > m1)
                    + usize::from(v2 > m2)
                    + usize::from(v2 > m3)
                    + usize::from(v2 > m4)
                    + usize::from(v2 > m5)
                    + usize::from(v2 > m6);
                rank_idx[p] = idx as u8;
                let d = i64::from(v - vals[idx]);
                sse_u64 += u64::from(w[p]) * (d * d) as u64;
            }
            sse_u64
        }
    };

    (sse, rank_idx)
}

/// Weighted Lloyd least-squares refit of `base` for 11-bit EAC, skipping clamped exact pixels.
#[inline]
fn refit_base_r11(
    values: &[i32; 16],
    weights: Option<&[u32; 16]>,
    base: i32,
    mult: i32,
    tbl: usize,
    rank_idx: &[u8; 16],
    spec: R11Spec,
) -> i32 {
    let mods = &SORTED_MODS[tbl];
    let step = if mult == 0 { 1 } else { mult * 8 };
    let mut sum = 0i64;
    let mut w_sum = 0i64;

    for p in 0..16 {
        let v = values[p];
        let delta = mods[usize::from(rank_idx[p])] * step;
        let raw = base * 8 + spec.offset + delta;
        if (v == spec.val_min && raw <= spec.val_min) || (v == spec.val_max && raw >= spec.val_max)
        {
            continue;
        }
        let wp = match weights {
            Some(w) => i64::from(w[p]),
            None => 1i64,
        };
        sum += wp * i64::from(v - spec.offset - delta);
        w_sum += wp;
    }

    if w_sum == 0 {
        return base;
    }
    let denom = w_sum * 8;
    let half = denom / 2;
    let avg = if sum >= 0 {
        (sum + half) / denom
    } else {
        (sum - half) / denom
    };
    (avg as i32).clamp(spec.base_min, spec.base_max)
}

struct EacR11Best {
    err: u64,
    base: i32,
    mult: u8,
    tbl: u8,
    ranks: [u8; 16],
}

impl EacR11Best {
    #[inline]
    fn record(&mut self, err: u64, base: i32, mult: i32, tbl: usize, ranks: [u8; 16]) {
        if err < self.err {
            self.err = err;
            self.base = base;
            self.mult = mult as u8;
            self.tbl = tbl as u8;
            self.ranks = ranks;
        }
    }
}

/// Computes per-pixel tangent-space Jacobian weights for `RG11` / `SignedRg11` under
/// [`crate::ErrorMetric::NormalXyz`].
///
/// Since `nz = sqrt(1 - nx^2 - ny^2)`, `||dN/dnx||^2 = 1 + nx^2 / nz^2` and
/// `||dN/dny||^2 = 1 + ny^2 / nz^2`. Returned weights lie in `256..=16384`.
#[must_use]
pub(crate) fn normal_rg11_weights(nx: &[f32; 16], ny: &[f32; 16]) -> ([u32; 16], [u32; 16]) {
    let mut wx = [256u32; 16];
    let mut wy = [256u32; 16];
    for p in 0..16 {
        let x = if nx[p].is_nan() {
            0.0
        } else {
            nx[p].clamp(-1.0, 1.0)
        };
        let y = if ny[p].is_nan() {
            0.0
        } else {
            ny[p].clamp(-1.0, 1.0)
        };
        let nz2 = (1.0 - x * x - y * y).max(0.02);
        wx[p] = ((1.0 + (x * x) / nz2) * 256.0)
            .round()
            .clamp(256.0, 16384.0) as u32;
        wy[p] = ((1.0 + (y * y) / nz2) * 256.0)
            .round()
            .clamp(256.0, 16384.0) as u32;
    }
    (wx, wy)
}

/// Encodes 16 column-major 11-bit samples into an 8-byte EAC R11 block.
///
/// - When `signed == false`, `raw_values` are clamped to `0..=2047`.
/// - When `signed == true`, `raw_values` are clamped to `-1023..=1023` and `base_codeword` is
///   strictly constrained to `-127..=127` (never emitting `0x80` / `-128`).
/// - Constant blocks hit an O(1) exact 0-error fast path for all 2048 unsigned and all 2047
///   signed values.
///
/// Returns `(encoded_block, was_constant)`.
#[must_use]
pub(crate) fn encode_eac_r11(
    raw_values: &[i32; 16],
    weights: Option<&[u32; 16]>,
    signed: bool,
    effort: u8,
) -> ([u8; 8], bool) {
    let spec = if signed {
        R11Spec::SIGNED
    } else {
        R11Spec::UNSIGNED
    };

    let mut values = [0i32; 16];
    let mut v_min = spec.val_max;
    let mut v_max = spec.val_min;
    let mut v_sum = 0i32;
    for p in 0..16 {
        let v = raw_values[p].clamp(spec.val_min, spec.val_max);
        values[p] = v;
        v_sum += v;
        if v < v_min {
            v_min = v;
        }
        if v > v_max {
            v_max = v;
        }
    }
    let v_mean = if v_sum >= 0 {
        (v_sum + 8) / 16
    } else {
        (v_sum - 8) / 16
    };

    // Constant fast path with exact 0 error for all 2048 unsigned and 2047 signed values.
    if v_min == v_max {
        if signed {
            let q = (v_min / 8).clamp(-127, 127);
            let rem = v_min - q * 8; // strictly in -7..=+7
            let (tbl, code) = SIGNED_CONST_MOD[(rem + 7) as usize];
            let base_byte = (q as i8) as u8;
            return (pack_eac(base_byte, 0, tbl, &[code; 16]), true);
        }
        let q = v_min / 8; // strictly in 0..=255
        let rem = v_min % 8; // strictly in 0..=7
        let (tbl, code) = UNSIGNED_CONST_MOD[rem as usize];
        return (pack_eac(q as u8, 0, tbl, &[code; 16]), true);
    }

    let span = v_max - v_min;
    let has_clamp_edge = v_min == spec.val_min || v_max == spec.val_max;

    let (mult_radius, base_polish, all_mults_when_clamped, exhaustive_mults): (
        i32,
        i32,
        bool,
        bool,
    ) = match effort {
        0..=34 => (1, 1, false, false),
        35..=59 => (2, 1, false, false),
        60..=84 => (4, 2, true, false),
        _ => (15, 3, true, true),
    };

    let tables: &[usize] = if effort < 16 {
        &FAST_TABLES
    } else {
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    };

    let mut best = EacR11Best {
        err: u64::MAX,
        base: spec.base_min,
        mult: 0,
        tbl: 13,
        ranks: [0u8; 16],
    };

    let weight_scale: u64 = match weights {
        Some(w) => (w.iter().map(|&v| u64::from(v)).sum::<u64>() / 16).max(1),
        None => 1,
    };
    let polish_floor = 4096u64.saturating_mul(weight_scale);

    let eval_and_refine = |best: &mut EacR11Best, base_seed: i32, mult: i32, tbl: usize| {
        let mut cur_base = base_seed.clamp(spec.base_min, spec.base_max);
        let (mut cur_err, mut cur_ranks) =
            eval_eac_r11_candidate(&values, weights, cur_base, mult, tbl, spec);
        best.record(cur_err, cur_base, mult, tbl, cur_ranks);
        if best.err == 0 {
            return;
        }

        let max_refit = if effort >= 35 { 3 } else { 2 };
        for _ in 0..max_refit {
            let next_base = refit_base_r11(&values, weights, cur_base, mult, tbl, &cur_ranks, spec);
            if next_base == cur_base {
                break;
            }
            let (next_err, next_ranks) =
                eval_eac_r11_candidate(&values, weights, next_base, mult, tbl, spec);
            best.record(next_err, next_base, mult, tbl, next_ranks);
            if best.err == 0 {
                return;
            }
            if next_err < cur_err {
                cur_base = next_base;
                cur_err = next_err;
                cur_ranks = next_ranks;
            } else {
                break;
            }
        }

        // Local ±polish (especially important for smooth mult = 0 gradients where base ±1 shifts by ±8).
        let should_polish = (mult == 0 && span <= 48)
            || (base_polish > 0
                && cur_err <= best.err.saturating_add(best.err >> 2).max(polish_floor));
        if should_polish {
            let radius = base_polish.max(1);
            for delta in 1..=radius {
                if cur_base - delta >= spec.base_min {
                    let b = cur_base - delta;
                    let (e, r) = eval_eac_r11_candidate(&values, weights, b, mult, tbl, spec);
                    best.record(e, b, mult, tbl, r);
                    if best.err == 0 {
                        return;
                    }
                }
                if cur_base + delta <= spec.base_max {
                    let b = cur_base + delta;
                    let (e, r) = eval_eac_r11_candidate(&values, weights, b, mult, tbl, spec);
                    best.record(e, b, mult, tbl, r);
                    if best.err == 0 {
                        return;
                    }
                }
            }
        }
    };

    let try_mult = |best: &mut EacR11Best, mult: i32, tbl: usize| {
        let min_mod = SORTED_MODS[tbl][0];
        let max_mod = SORTED_MODS[tbl][7];
        let step = if mult == 0 { 1 } else { mult * 8 };
        let b_lo = v_max - max_mod * step - spec.offset;
        let b_hi = v_min - min_mod * step - spec.offset;
        let mid = i32::midpoint(b_lo, b_hi);
        let base0 = div_round_8(mid).clamp(spec.base_min, spec.base_max);
        eval_and_refine(best, base0, mult, tbl);
        if best.err == 0 {
            return;
        }
        if effort >= 16 && (b_hi - b_lo) > 48 {
            let base_mean = div_round_8(v_mean - spec.offset).clamp(spec.base_min, spec.base_max);
            if base_mean != base0 {
                eval_and_refine(best, base_mean, mult, tbl);
                if best.err == 0 {
                    return;
                }
            }
            if has_clamp_edge || effort >= 60 {
                let b_lo_q = div_round_8(b_lo).clamp(spec.base_min, spec.base_max);
                if b_lo_q != base0 && b_lo_q != base_mean {
                    eval_and_refine(best, b_lo_q, mult, tbl);
                    if best.err == 0 {
                        return;
                    }
                }
                let b_hi_q = div_round_8(b_hi).clamp(spec.base_min, spec.base_max);
                if b_hi_q != base0 && b_hi_q != base_mean && b_hi_q != b_lo_q {
                    eval_and_refine(best, b_hi_q, mult, tbl);
                    if best.err == 0 {
                        return;
                    }
                }
                let q_lo =
                    div_round_8(i32::midpoint(b_lo, mid)).clamp(spec.base_min, spec.base_max);
                if q_lo != base0 && q_lo != base_mean && q_lo != b_lo_q && q_lo != b_hi_q {
                    eval_and_refine(best, q_lo, mult, tbl);
                    if best.err == 0 {
                        return;
                    }
                }
                let q_hi =
                    div_round_8(i32::midpoint(b_hi, mid)).clamp(spec.base_min, spec.base_max);
                if q_hi != base0
                    && q_hi != base_mean
                    && q_hi != b_lo_q
                    && q_hi != b_hi_q
                    && q_hi != q_lo
                {
                    eval_and_refine(best, q_hi, mult, tbl);
                }
            }
        }
    };

    'outer: for &tbl in tables {
        let min_mod = SORTED_MODS[tbl][0];
        let max_mod = SORTED_MODS[tbl][7];
        let mod_span = max_mod - min_mod;

        let (m_lo, m_hi) = if exhaustive_mults || (all_mults_when_clamped && has_clamp_edge) {
            (0, 15)
        } else {
            let m_est = ((span + mod_span * 4) / (mod_span * 8)).clamp(0, 15);
            let lo = (m_est - mult_radius).max(0);
            let extra_hi = if has_clamp_edge && effort >= 16 { 4 } else { 0 };
            let hi = (m_est + mult_radius + extra_hi).min(15);
            (lo, hi)
        };

        // Always test mult = 0 for smooth 11-bit gradients even when m_lo > 0.
        if m_lo > 0 && span <= 160 {
            try_mult(&mut best, 0, tbl);
            if best.err == 0 {
                break 'outer;
            }
        }

        for mult in m_lo..=m_hi {
            try_mult(&mut best, mult, tbl);
            if best.err == 0 {
                break 'outer;
            }
        }

        if has_clamp_edge && effort >= 35 && m_hi < 15 {
            try_mult(&mut best, 15, tbl);
            if best.err == 0 {
                break 'outer;
            }
        }
    }

    // Extra ±2 base polish on winning (tbl, mult) for balanced effort.
    if (35..60).contains(&effort) && best.err > 0 {
        let base_c = best.base;
        let mult_c = i32::from(best.mult);
        let tbl_c = usize::from(best.tbl);
        for delta in [-2, 2] {
            let cand = base_c + delta;
            if (spec.base_min..=spec.base_max).contains(&cand) {
                let (e, r) = eval_eac_r11_candidate(&values, weights, cand, mult_c, tbl_c, spec);
                best.record(e, cand, mult_c, tbl_c, r);
            }
        }
    }

    let mut codes = [0u8; 16];
    for p in 0..16 {
        codes[p] = SORTED_TO_CODE[usize::from(best.ranks[p])];
    }
    let base_byte = if signed {
        (best.base.clamp(-127, 127) as i8) as u8
    } else {
        best.base.clamp(0, 255) as u8
    };
    (pack_eac(base_byte, best.mult, best.tbl, &codes), false)
}

/// Decodes an 8-byte 11-bit EAC block directly into normalized `[-1.0, 1.0]` tangent components.
#[inline]
fn decode_r11_to_tangent(blk: [u8; 8], signed: bool) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    let mult = i32::from(blk[1] >> 4);
    let tbl = usize::from(blk[1] & 0xF);
    let step = if mult == 0 { 1 } else { mult * 8 };
    let idx48 = (u64::from(blk[2]) << 40)
        | (u64::from(blk[3]) << 32)
        | (u64::from(blk[4]) << 24)
        | (u64::from(blk[5]) << 16)
        | (u64::from(blk[6]) << 8)
        | u64::from(blk[7]);

    if signed {
        let base = i32::from((blk[0] as i8).max(-127));
        let center = base * 8;
        for (p, dst) in out.iter_mut().enumerate() {
            let code = ((idx48 >> (45 - 3 * p)) & 7) as usize;
            let raw = (center + EAC_MOD[tbl][code] * step).clamp(-1023, 1023);
            *dst = (raw as f32) / 1023.0;
        }
    } else {
        let base = i32::from(blk[0]);
        let center = base * 8 + 4;
        for (p, dst) in out.iter_mut().enumerate() {
            let code = ((idx48 >> (45 - 3 * p)) & 7) as usize;
            let raw = (center + EAC_MOD[tbl][code] * step).clamp(0, 2047);
            *dst = ((raw as f32) / 2047.0).mul_add(2.0, -1.0);
        }
    }
    out
}

/// Exact 16-pixel squared 3D unit-normal chord error `sum_p ||u_p - v_p||^2` for reconstructed
/// tangent-space normals `v_p = normalize(qx, qy, sqrt(max(0, 1 - qx^2 - qy^2)))`.
#[inline]
fn eval_rg11_normal_err(
    ux: &[f32; 16],
    uy: &[f32; 16],
    uz: &[f32; 16],
    qx: &[f32; 16],
    qy: &[f32; 16],
) -> f64 {
    let mut total = 0.0f64;
    for p in 0..16 {
        let x = qx[p];
        let y = qy[p];
        let r2 = x.mul_add(x, y * y);
        let (vx, vy, vz) = if r2 <= 1.0 {
            (x, y, (1.0 - r2).sqrt())
        } else {
            let inv = 1.0 / r2.sqrt();
            (x * inv, y * inv, 0.0)
        };
        let dx = ux[p] - vx;
        let dy = uy[p] - vy;
        let dz = uz[p] - vz;
        total += f64::from(dx.mul_add(dx, dy.mul_add(dy, dz * dz)));
    }
    total
}

/// Computes the globally optimal target for one tangent channel given the already-quantized
/// other channel: `opt = sqrt(max(0, 1 - q_fixed^2)) * u_other / sqrt(u_other^2 + u_z^2)`.
#[inline]
fn spherical_compensate_target(
    u_other: &[f32; 16],
    uz: &[f32; 16],
    q_fixed: &[f32; 16],
    signed: bool,
) -> [i32; 16] {
    let mut out = [0i32; 16];
    for p in 0..16 {
        let qf = q_fixed[p];
        let r_rem = (1.0 - qf * qf).max(0.0).sqrt();
        let s = u_other[p].mul_add(u_other[p], uz[p] * uz[p]).sqrt();
        let opt = if s > 1e-6 {
            (r_rem * (u_other[p] / s)).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        out[p] = if signed {
            (opt * 1023.0).round() as i32
        } else {
            (opt.mul_add(0.5, 0.5) * 2047.0).round() as i32
        };
    }
    out
}

/// Joint tangent-space normal-map encoder for `RG11` / `SIGNED_RG11` under `ErrorMetric::NormalXyz`.
///
/// Combines Jacobian-weighted 11-bit EAC encoding with exact closed-form spherical compensation
/// (`qy_opt = sqrt(1 - qx^2) * uy / sqrt(uy^2 + uz^2)` and symmetric `qx_opt`), reusing unweighted
/// encodings when per-pixel weights are uniform and gating secondary passes by `effort`.
#[must_use]
pub(crate) fn encode_rg11_normalxyz(
    nx: &[f32; 16],
    ny: &[f32; 16],
    vals_r: &[i32; 16],
    vals_g: &[i32; 16],
    signed: bool,
    effort: u8,
) -> ([u8; 8], [u8; 8], bool) {
    let mut ux = [0.0f32; 16];
    let mut uy = [0.0f32; 16];
    let mut uz = [1.0f32; 16];
    for p in 0..16 {
        let x = if nx[p].is_nan() {
            0.0
        } else {
            nx[p].clamp(-1.0, 1.0)
        };
        let y = if ny[p].is_nan() {
            0.0
        } else {
            ny[p].clamp(-1.0, 1.0)
        };
        let r2 = x.mul_add(x, y * y);
        if r2 <= 1.0 {
            ux[p] = x;
            uy[p] = y;
            uz[p] = (1.0 - r2).sqrt();
        } else {
            let inv = 1.0 / r2.sqrt();
            ux[p] = x * inv;
            uy[p] = y * inv;
            uz[p] = 0.0;
        }
    }

    // Candidate 0: exact unweighted baseline (guarantees NormalXyz never regresses vs Rgb/numeric).
    let (br_u, cr_u) = encode_eac_r11(vals_r, None, signed, effort);
    let (bg_u, cg_u) = encode_eac_r11(vals_g, None, signed, effort);
    if cr_u && cg_u {
        return (br_u, bg_u, true);
    }

    let qx_u = decode_r11_to_tangent(br_u, signed);
    let qy_u = decode_r11_to_tangent(bg_u, signed);
    let mut best_r = br_u;
    let mut best_g = bg_u;
    let mut best_err = eval_rg11_normal_err(&ux, &uy, &uz, &qx_u, &qy_u);
    if best_err == 0.0 {
        return (best_r, best_g, false);
    }

    let (wx, wy) = normal_rg11_weights(&ux, &uy);
    let wx_uniform = wx.iter().all(|&w| w == wx[0]);
    let wy_uniform = wy.iter().all(|&w| w == wy[0]);
    let wx_opt = (!wx_uniform).then_some(&wx);
    let wy_opt = (!wy_uniform).then_some(&wy);

    // Candidate 1: Jacobian-weighted X (reusing unweighted when uniform) + spherically compensated Y.
    let (br_w, qx_w) = if wx_uniform {
        (br_u, qx_u)
    } else {
        let (br, _) = encode_eac_r11(vals_r, wx_opt, signed, effort);
        (br, decode_r11_to_tangent(br, signed))
    };
    let vals_g_comp = spherical_compensate_target(&uy, &uz, &qx_w, signed);
    let (bg_c, _) = encode_eac_r11(&vals_g_comp, wy_opt, signed, effort);
    let qy_c = decode_r11_to_tangent(bg_c, signed);
    let err1 = eval_rg11_normal_err(&ux, &uy, &uz, &qx_w, &qy_c);
    if err1 < best_err {
        best_err = err1;
        best_r = br_w;
        best_g = bg_c;
    }

    // Ultra-fast tier (effort < 16): baseline + 1 compensated pass (<= 4 encode_eac_r11 calls).
    if effort < 16 || best_err == 0.0 {
        return (best_r, best_g, false);
    }

    // Secondary unweighted-X retry reserved for effort >= 35.
    if effort >= 35 && br_w != br_u {
        let vals_g_comp_u = spherical_compensate_target(&uy, &uz, &qx_u, signed);
        let (bg_cu, _) = encode_eac_r11(&vals_g_comp_u, wy_opt, signed, effort);
        let qy_cu = decode_r11_to_tangent(bg_cu, signed);
        let err1u = eval_rg11_normal_err(&ux, &uy, &uz, &qx_u, &qy_cu);
        if err1u < best_err {
            best_err = err1u;
            best_r = br_u;
            best_g = bg_cu;
        }
    }

    // Candidate 2: Jacobian-weighted Y (reusing unweighted when uniform) + spherically compensated X.
    let (bg_w, qy_w) = if wy_uniform {
        (bg_u, qy_u)
    } else {
        let (bg, _) = encode_eac_r11(vals_g, wy_opt, signed, effort);
        (bg, decode_r11_to_tangent(bg, signed))
    };
    let vals_r_comp = spherical_compensate_target(&ux, &uz, &qy_w, signed);
    let (br_c, _) = encode_eac_r11(&vals_r_comp, wx_opt, signed, effort);
    let qx_c = decode_r11_to_tangent(br_c, signed);
    let err2 = eval_rg11_normal_err(&ux, &uy, &uz, &qx_c, &qy_w);
    if err2 < best_err {
        best_err = err2;
        best_r = br_c;
        best_g = bg_w;
    }

    // Secondary unweighted-Y retry reserved for effort >= 35.
    if effort >= 35 && bg_w != bg_u {
        let vals_r_comp_u = spherical_compensate_target(&ux, &uz, &qy_u, signed);
        let (br_cu, _) = encode_eac_r11(&vals_r_comp_u, wx_opt, signed, effort);
        let qx_cu = decode_r11_to_tangent(br_cu, signed);
        let err2u = eval_rg11_normal_err(&ux, &uy, &uz, &qx_cu, &qy_u);
        if err2u < best_err {
            best_r = br_cu;
            best_g = bg_u;
        }
    }

    (best_r, best_g, false)
}
