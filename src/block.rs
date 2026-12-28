//! Image dimensions, 4x4 column-major `SoA` pixel blocks, and perceptual/alpha error weights.

use core::fmt;
use core::str::FromStr;

use crate::error::EncodeError;
use crate::format::TextureFormat;

/// Validated non-zero 2D image dimensions with overflow-checked block counts and byte lengths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dimensions {
    width: u32,
    height: u32,
    blocks_x: u32,
    blocks_y: u32,
    rgba_len: usize,
    encoded_len: usize,
}

impl Dimensions {
    /// Creates validated dimensions for a non-empty `width x height` image.
    ///
    /// Rejects dimensions whose RGBA or ETC2 byte lengths would overflow `usize` or exceed
    /// `isize::MAX` (Rust's maximum legal allocation size).
    ///
    /// # Errors
    /// Returns [`EncodeError::InvalidDimensions`] if either dimension is zero, or
    /// [`EncodeError::DimensionsOverflow`] if RGBA or ETC2 buffer sizes overflow `usize` or
    /// exceed `isize::MAX`.
    pub fn new(width: u32, height: u32) -> Result<Self, EncodeError> {
        if width == 0 || height == 0 {
            return Err(EncodeError::InvalidDimensions { width, height });
        }

        let blocks_x = width.div_ceil(4);
        let blocks_y = height.div_ceil(4);

        let w = usize::try_from(width)
            .map_err(|_| EncodeError::DimensionsOverflow { width, height })?;
        let h = usize::try_from(height)
            .map_err(|_| EncodeError::DimensionsOverflow { width, height })?;
        let bx = usize::try_from(blocks_x)
            .map_err(|_| EncodeError::DimensionsOverflow { width, height })?;
        let by = usize::try_from(blocks_y)
            .map_err(|_| EncodeError::DimensionsOverflow { width, height })?;

        let rgba_len = w
            .checked_mul(h)
            .and_then(|px| px.checked_mul(4))
            .ok_or(EncodeError::DimensionsOverflow { width, height })?;

        let encoded_len = bx
            .checked_mul(by)
            .and_then(|n| n.checked_mul(16))
            .ok_or(EncodeError::DimensionsOverflow { width, height })?;

        let max_alloc = isize::MAX as usize;
        if rgba_len > max_alloc || encoded_len > max_alloc {
            return Err(EncodeError::DimensionsOverflow { width, height });
        }

        Ok(Self {
            width,
            height,
            blocks_x,
            blocks_y,
            rgba_len,
            encoded_len,
        })
    }

    /// Image width in pixels.
    #[must_use]
    #[inline]
    pub const fn width(self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    #[must_use]
    #[inline]
    pub const fn height(self) -> u32 {
        self.height
    }

    /// Number of 4x4 blocks horizontally (`ceil(width / 4)`).
    #[must_use]
    #[inline]
    pub const fn blocks_x(self) -> u32 {
        self.blocks_x
    }

    /// Number of 4x4 blocks vertically (`ceil(height / 4)`).
    #[must_use]
    #[inline]
    pub const fn blocks_y(self) -> u32 {
        self.blocks_y
    }

    /// Total number of 4x4 blocks (`blocks_x * blocks_y`).
    #[must_use]
    #[inline]
    pub const fn block_count(self) -> usize {
        self.encoded_len / 16
    }

    /// Byte length of a tightly packed RGBA8 image (`width * height * 4`).
    #[must_use]
    #[inline]
    pub const fn rgba_byte_len(self) -> usize {
        self.rgba_len
    }

    /// Byte length of the encoded `ETC2_RGBA8_EAC` mip-0 payload (`block_count * 16`).
    #[must_use]
    #[inline]
    pub const fn encoded_byte_len(self) -> usize {
        self.encoded_len
    }

    /// Byte length of the encoded mip-0 payload for `format` (`block_count * format.block_byte_len()`).
    #[must_use]
    #[inline]
    pub const fn encoded_byte_len_for(self, format: TextureFormat) -> usize {
        self.block_count() * format.block_byte_len()
    }

    /// Number of scalar `f32` samples in an `R11` / `SIGNED_R11` image (`width * height`).
    #[must_use]
    #[inline]
    pub const fn r11_sample_len(self) -> usize {
        self.rgba_len / 4
    }

    /// Number of interleaved `f32` samples in an `RG11` / `SIGNED_RG11` image (`width * height * 2`).
    #[must_use]
    #[inline]
    pub const fn rg11_sample_len(self) -> usize {
        (self.rgba_len / 4) * 2
    }
}

/// Color distortion metric minimized when searching ETC2 RGB modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ErrorMetric {
    /// BT.709 perceptual channel weights `(2126, 7152, 722)` multiplied by quadratic alpha weights.
    #[default]
    Rec709Alpha,
    /// Uniform RGB channel weights `(1, 1, 1)` multiplied by quadratic alpha weights.
    Rgba,
    /// Uniform RGB channel weights `(1, 1, 1)` with uniform pixel weight `255` (ignores alpha).
    Rgb,
    /// Tangent-space normal map angular + length distortion metric.
    NormalXyz,
}

impl ErrorMetric {
    /// Returns the canonical metric identifier string.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Rec709Alpha => "rec709-alpha",
            Self::Rgba => "rgba",
            Self::Rgb => "rgb",
            Self::NormalXyz => "normalxyz",
        }
    }
}

impl fmt::Display for ErrorMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.canonical_name())
    }
}

impl FromStr for ErrorMetric {
    type Err = EncodeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let norm = s.trim().to_ascii_lowercase();
        match norm.as_str() {
            "rec709-alpha" | "rec709_alpha" | "rec709" => Ok(Self::Rec709Alpha),
            "rgba" => Ok(Self::Rgba),
            "rgb" | "numeric" | "rgbx" => Ok(Self::Rgb),
            "normalxyz" | "normal_xyz" | "normal-xyz" | "normal" => Ok(Self::NormalXyz),
            _ => Err(EncodeError::UnsupportedMetric {
                metric: s.trim().to_owned(),
            }),
        }
    }
}

/// Structure-of-Arrays 4x4 RGBA8 pixel block in ETC2 column-major order (`p = x * 4 + y`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block4x4 {
    /// Red channel in column-major order (`p = x * 4 + y`).
    pub r: [u8; 16],
    /// Green channel in column-major order (`p = x * 4 + y`).
    pub g: [u8; 16],
    /// Blue channel in column-major order (`p = x * 4 + y`).
    pub b: [u8; 16],
    /// Alpha channel in column-major order (`p = x * 4 + y`).
    pub a: [u8; 16],
}

impl Block4x4 {
    /// Constructs a column-major `SoA` block from 16 row-major `[r, g, b, a]` pixels (`idx = y * 4 + x`).
    #[must_use]
    pub const fn from_row_major_rgba(pixels: &[[u8; 4]; 16]) -> Self {
        let mut r = [0u8; 16];
        let mut g = [0u8; 16];
        let mut b = [0u8; 16];
        let mut a = [0u8; 16];
        let mut x = 0usize;
        while x < 4 {
            let mut y = 0usize;
            while y < 4 {
                let p = x * 4 + y;
                let src = pixels[y * 4 + x];
                r[p] = src[0];
                g[p] = src[1];
                b[p] = src[2];
                a[p] = src[3];
                y += 1;
            }
            x += 1;
        }
        Self { r, g, b, a }
    }

    /// Converts this column-major `SoA` block to 16 row-major `[r, g, b, a]` pixels (`idx = y * 4 + x`).
    #[must_use]
    pub const fn to_row_major_rgba(&self) -> [[u8; 4]; 16] {
        let mut out = [[0u8; 4]; 16];
        let mut x = 0usize;
        while x < 4 {
            let mut y = 0usize;
            while y < 4 {
                let p = x * 4 + y;
                out[y * 4 + x] = [self.r[p], self.g[p], self.b[p], self.a[p]];
                y += 1;
            }
            x += 1;
        }
        out
    }

    /// Extracts block `(bx, by)` from a tightly packed row-major RGBA8 image by clamping
    /// out-of-bounds coordinates to the last valid edge pixel.
    ///
    /// # Panics
    /// Panics if `rgba.len() < dims.rgba_byte_len()`, `bx >= dims.blocks_x()`, or
    /// `by >= dims.blocks_y()`.
    #[must_use]
    pub fn extract(rgba: &[u8], dims: Dimensions, bx: u32, by: u32) -> Self {
        assert!(
            rgba.len() >= dims.rgba_byte_len() && bx < dims.blocks_x() && by < dims.blocks_y(),
            "block ({bx}, {by}) out of bounds for {}x{} buffer ({} bytes)",
            dims.width(),
            dims.height(),
            rgba.len()
        );

        let w = dims.width() as usize;
        let h = dims.height() as usize;
        let stride = w * 4;
        let x0 = (bx as usize) * 4;
        let y0 = (by as usize) * 4;

        let mut r = [0u8; 16];
        let mut g = [0u8; 16];
        let mut b = [0u8; 16];
        let mut a = [0u8; 16];

        if x0 + 4 <= w && y0 + 4 <= h {
            for y in 0..4 {
                let row_off = (y0 + y) * stride + x0 * 4;
                let row = &rgba[row_off..row_off + 16];
                for x in 0..4 {
                    let p = x * 4 + y;
                    let c = x * 4;
                    r[p] = row[c];
                    g[p] = row[c + 1];
                    b[p] = row[c + 2];
                    a[p] = row[c + 3];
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
                    let off = row_off + sx * 4;
                    let p = x * 4 + y;
                    r[p] = rgba[off];
                    g[p] = rgba[off + 1];
                    b[p] = rgba[off + 2];
                    a[p] = rgba[off + 3];
                }
            }
        }

        Self { r, g, b, a }
    }

    /// Returns `Some(alpha)` if all 16 pixels have identical alpha values.
    #[must_use]
    #[inline]
    pub fn constant_alpha(&self) -> Option<u8> {
        let a0 = self.a[0];
        if self.a.iter().all(|&v| v == a0) {
            Some(a0)
        } else {
            None
        }
    }

    /// Returns `Some([r, g, b])` if all 16 pixels have identical RGB values.
    #[must_use]
    #[inline]
    pub fn solid_rgb(&self) -> Option<[u8; 3]> {
        let r0 = self.r[0];
        let g0 = self.g[0];
        let b0 = self.b[0];
        for p in 1..16 {
            if self.r[p] != r0 || self.g[p] != g0 || self.b[p] != b0 {
                return None;
            }
        }
        Some([r0, g0, b0])
    }

    /// Returns `Some([r, g, b])` if every pixel with non-zero weight in `weights` shares the same RGB.
    #[must_use]
    #[inline]
    pub fn solid_weighted_rgb(&self, weights: &BlockWeights) -> Option<[u8; 3]> {
        let mut first: Option<[u8; 3]> = None;
        for p in 0..16 {
            if weights.w[p] == 0 {
                continue;
            }
            let c = [self.r[p], self.g[p], self.b[p]];
            match first {
                None => first = Some(c),
                Some(f) if f != c => return None,
                Some(_) => {}
            }
        }
        first
    }
}

/// Precomputed compact integer channel and per-pixel weights for a 4x4 block (36 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockWeights {
    /// Red channel integer weight (`2126` for Rec.709, `1` for RGB/RGBA).
    pub wr: u32,
    /// Green channel integer weight (`7152` for Rec.709, `1` for RGB/RGBA).
    pub wg: u32,
    /// Blue channel integer weight (`722` for Rec.709, `1` for RGB/RGBA).
    pub wb: u32,
    /// Sum of `w` across all 16 pixels (guaranteed `> 0`).
    pub sum_w: u32,
    /// Per-pixel weight in column-major order (`0..=255`).
    pub w: [u8; 16],
    /// Whether all 16 per-pixel weights are identical (enables closed-form Planar LS).
    pub uniform: bool,
    /// Whether an alpha-weighted metric encountered a completely transparent block (`a == 0` everywhere).
    pub all_zero_alpha: bool,
}

impl BlockWeights {
    /// Computes weights for `block` under the selected [`ErrorMetric`].
    ///
    /// For alpha-weighted metrics (`Rec709Alpha` and `Rgba`), `w[p] = 0` when `a == 0` and
    /// `w[p] = (a*a + 254) / 255` when `a > 0`. If all 16 pixels have `a == 0`, falls back
    /// to uniform `[255; 16]` and sets `all_zero_alpha = true`.
    #[must_use]
    pub fn from_block(block: &Block4x4, metric: ErrorMetric) -> Self {
        let (wr, wg, wb) = match metric {
            ErrorMetric::Rec709Alpha => (2126u32, 7152u32, 722u32),
            ErrorMetric::Rgba | ErrorMetric::Rgb | ErrorMetric::NormalXyz => (1u32, 1u32, 1u32),
        };

        if matches!(metric, ErrorMetric::Rgb | ErrorMetric::NormalXyz) {
            return Self {
                wr,
                wg,
                wb,
                sum_w: 16 * 255,
                w: [255; 16],
                uniform: true,
                all_zero_alpha: false,
            };
        }

        let mut w = [0u8; 16];
        let mut sum_w = 0u32;
        for p in 0..16 {
            let a = u32::from(block.a[p]);
            let wp = if a == 0 { 0 } else { (a * a).div_ceil(255) };
            w[p] = wp as u8;
            sum_w += wp;
        }

        if sum_w == 0 {
            return Self {
                wr,
                wg,
                wb,
                sum_w: 16 * 255,
                w: [255; 16],
                uniform: true,
                all_zero_alpha: true,
            };
        }

        let w0 = w[0];
        let uniform = w.iter().all(|&v| v == w0);
        Self {
            wr,
            wg,
            wb,
            sum_w,
            w,
            uniform,
            all_zero_alpha: false,
        }
    }

    /// Computes format-aware weights for `block` under `metric` and `format`.
    ///
    /// - Opaque formats (`Etc1`, `Rgb8`, `Srgb8`): uniform pixel weight `255` (no alpha channel).
    /// - Punch-through alpha formats (`Rgb8A1`, `Srgb8A1`): binary weight `255` for `a >= 128`, `0` for `a < 128`.
    /// - EAC alpha formats (`Rgba8`, `Srgba8`): identical to [`Self::from_block`].
    #[must_use]
    pub(crate) fn from_block_for_format(
        block: &Block4x4,
        metric: ErrorMetric,
        format: TextureFormat,
    ) -> Self {
        let (wr, wg, wb) = match metric {
            ErrorMetric::Rec709Alpha => (2126u32, 7152u32, 722u32),
            ErrorMetric::Rgba | ErrorMetric::Rgb | ErrorMetric::NormalXyz => (1u32, 1u32, 1u32),
        };

        if format.is_punchthrough_alpha() {
            let mut w = [0u8; 16];
            let mut sum_w = 0u32;
            for p in 0..16 {
                if block.a[p] >= 128 {
                    w[p] = 255;
                    sum_w += 255;
                }
            }
            if sum_w == 0 {
                return Self {
                    wr,
                    wg,
                    wb,
                    sum_w: 16 * 255,
                    w: [255; 16],
                    uniform: true,
                    all_zero_alpha: true,
                };
            }
            let uniform = sum_w == 16 * 255;
            return Self {
                wr,
                wg,
                wb,
                sum_w,
                w,
                uniform,
                all_zero_alpha: false,
            };
        }

        if !format.has_alpha() {
            return Self {
                wr,
                wg,
                wb,
                sum_w: 16 * 255,
                w: [255; 16],
                uniform: true,
                all_zero_alpha: false,
            };
        }

        Self::from_block(block, metric)
    }

    /// Computes exact weighted squared RGB error for pixel `p` given channel differences.
    ///
    /// Returns `0` if `p >= 16` and uses saturating `u64` arithmetic so extreme deltas or
    /// caller-mutated weights never panic under `overflow-checks = true`.
    #[must_use]
    #[inline]
    pub const fn pixel_error(&self, p: usize, dr: i32, dg: i32, db: i32) -> u64 {
        if p >= 16 {
            return 0;
        }
        let r_abs = dr.unsigned_abs() as u64;
        let g_abs = dg.unsigned_abs() as u64;
        let b_abs = db.unsigned_abs() as u64;
        let r2 = r_abs.saturating_mul(r_abs);
        let g2 = g_abs.saturating_mul(g_abs);
        let b2 = b_abs.saturating_mul(b_abs);
        let weighted_rgb = (self.wr as u64)
            .saturating_mul(r2)
            .saturating_add((self.wg as u64).saturating_mul(g2))
            .saturating_add((self.wb as u64).saturating_mul(b2));
        (self.w[p] as u64).saturating_mul(weighted_rgb)
    }
}
