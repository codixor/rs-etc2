//! OpenGL ES 3.0 ETC1/ETC2/EAC texture formats, GL enum constants, and IEC 61966-2-1 sRGB LUTs.

use core::fmt;
use core::str::FromStr;

use crate::error::EncodeError;

/// OpenGL ES 2.0/3.0 internal format `GL_ETC1_RGB8_OES` (`0x8D64`).
pub const GL_ETC1_RGB8_OES: u32 = 0x8D64;

/// OpenGL ES 3.0 internal format `GL_COMPRESSED_R11_EAC` (`0x9270`).
pub const GL_COMPRESSED_R11_EAC: u32 = 0x9270;

/// OpenGL ES 3.0 internal format `GL_COMPRESSED_SIGNED_R11_EAC` (`0x9271`).
pub const GL_COMPRESSED_SIGNED_R11_EAC: u32 = 0x9271;

/// OpenGL ES 3.0 internal format `GL_COMPRESSED_RG11_EAC` (`0x9272`).
pub const GL_COMPRESSED_RG11_EAC: u32 = 0x9272;

/// OpenGL ES 3.0 internal format `GL_COMPRESSED_SIGNED_RG11_EAC` (`0x9273`).
pub const GL_COMPRESSED_SIGNED_RG11_EAC: u32 = 0x9273;

/// OpenGL ES 3.0 internal format `GL_COMPRESSED_RGB8_ETC2` (`0x9274`).
pub const GL_COMPRESSED_RGB8_ETC2: u32 = 0x9274;

/// OpenGL ES 3.0 internal format `GL_COMPRESSED_SRGB8_ETC2` (`0x9275`).
pub const GL_COMPRESSED_SRGB8_ETC2: u32 = 0x9275;

/// OpenGL ES 3.0 internal format `GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2` (`0x9276`).
pub const GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2: u32 = 0x9276;

/// OpenGL ES 3.0 internal format `GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2` (`0x9277`).
pub const GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2: u32 = 0x9277;

/// OpenGL ES 3.0 internal format `GL_COMPRESSED_RGBA8_ETC2_EAC` (`0x9278`).
pub const GL_COMPRESSED_RGBA8_ETC2_EAC: u32 = 0x9278;

/// OpenGL ES 3.0 internal format `GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC` (`0x9279`).
pub const GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC: u32 = 0x9279;

/// OpenGL base internal format `GL_RED` (`0x1903`).
pub const GL_RED: u32 = 0x1903;

/// OpenGL base internal format `GL_RG` (`0x8227`).
pub const GL_RG: u32 = 0x8227;

/// OpenGL base internal format `GL_RGB` (`0x1907`).
pub const GL_RGB: u32 = 0x1907;

/// OpenGL base internal format `GL_RGBA` (`0x1908`).
pub const GL_RGBA: u32 = 0x1908;

/// All 11 OpenGL ES 3.0 ETC1 / ETC2 / EAC compressed texture formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TextureFormat {
    /// `GL_ETC1_RGB8_OES` (`0x8D64`, `GL_RGB`, 8 bytes/block, Individual + Differential only).
    Etc1,
    /// `GL_COMPRESSED_RGB8_ETC2` (`0x9274`, `GL_RGB`, 8 bytes/block, 5-mode ETC2 RGB).
    Rgb8,
    /// `GL_COMPRESSED_SRGB8_ETC2` (`0x9275`, `GL_RGB`, 8 bytes/block, sRGB 5-mode ETC2 RGB).
    Srgb8,
    /// `GL_COMPRESSED_RGBA8_ETC2_EAC` (`0x9278`, `GL_RGBA`, 16 bytes/block, 8-bit EAC alpha + 5-mode RGB).
    #[default]
    Rgba8,
    /// `GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC` (`0x9279`, `GL_RGBA`, 16 bytes/block, linear 8-bit EAC alpha + sRGB 5-mode RGB).
    Srgba8,
    /// `GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2` (`0x9276`, `GL_RGBA`, 8 bytes/block, 1-bit punch-through alpha).
    Rgb8A1,
    /// `GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2` (`0x9277`, `GL_RGBA`, 8 bytes/block, sRGB + 1-bit punch-through alpha).
    Srgb8A1,
    /// `GL_COMPRESSED_R11_EAC` (`0x9270`, `GL_RED`, 8 bytes/block, unsigned 11-bit EAC).
    R11,
    /// `GL_COMPRESSED_SIGNED_R11_EAC` (`0x9271`, `GL_RED`, 8 bytes/block, signed 11-bit EAC).
    SignedR11,
    /// `GL_COMPRESSED_RG11_EAC` (`0x9272`, `GL_RG`, 16 bytes/block, 2x unsigned 11-bit EAC).
    Rg11,
    /// `GL_COMPRESSED_SIGNED_RG11_EAC` (`0x9273`, `GL_RG`, 16 bytes/block, 2x signed 11-bit EAC).
    SignedRg11,
}

impl TextureFormat {
    /// Complete ordered list of all 11 supported OpenGL ES 3.0 ETC1/ETC2/EAC formats.
    pub const ALL: [Self; 11] = [
        Self::Etc1,
        Self::Rgb8,
        Self::Srgb8,
        Self::Rgba8,
        Self::Srgba8,
        Self::Rgb8A1,
        Self::Srgb8A1,
        Self::R11,
        Self::SignedR11,
        Self::Rg11,
        Self::SignedRg11,
    ];

    /// Maps an OpenGL `glInternalFormat` enum value to a [`TextureFormat`].
    #[must_use]
    pub const fn from_gl_internal_format(gl_internal_format: u32) -> Option<Self> {
        match gl_internal_format {
            GL_ETC1_RGB8_OES => Some(Self::Etc1),
            GL_COMPRESSED_RGB8_ETC2 => Some(Self::Rgb8),
            GL_COMPRESSED_SRGB8_ETC2 => Some(Self::Srgb8),
            GL_COMPRESSED_RGBA8_ETC2_EAC => Some(Self::Rgba8),
            GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC => Some(Self::Srgba8),
            GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2 => Some(Self::Rgb8A1),
            GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2 => Some(Self::Srgb8A1),
            GL_COMPRESSED_R11_EAC => Some(Self::R11),
            GL_COMPRESSED_SIGNED_R11_EAC => Some(Self::SignedR11),
            GL_COMPRESSED_RG11_EAC => Some(Self::Rg11),
            GL_COMPRESSED_SIGNED_RG11_EAC => Some(Self::SignedRg11),
            _ => None,
        }
    }

    /// Returns the OpenGL ES 3.0 `glInternalFormat` enum value for this format.
    #[must_use]
    pub const fn gl_internal_format(self) -> u32 {
        match self {
            Self::Etc1 => GL_ETC1_RGB8_OES,
            Self::Rgb8 => GL_COMPRESSED_RGB8_ETC2,
            Self::Srgb8 => GL_COMPRESSED_SRGB8_ETC2,
            Self::Rgba8 => GL_COMPRESSED_RGBA8_ETC2_EAC,
            Self::Srgba8 => GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC,
            Self::Rgb8A1 => GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2,
            Self::Srgb8A1 => GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2,
            Self::R11 => GL_COMPRESSED_R11_EAC,
            Self::SignedR11 => GL_COMPRESSED_SIGNED_R11_EAC,
            Self::Rg11 => GL_COMPRESSED_RG11_EAC,
            Self::SignedRg11 => GL_COMPRESSED_SIGNED_RG11_EAC,
        }
    }

    /// Returns the OpenGL `glBaseInternalFormat` enum value (`GL_RED`, `GL_RG`, `GL_RGB`, or `GL_RGBA`).
    #[must_use]
    pub const fn gl_base_internal_format(self) -> u32 {
        match self {
            Self::Etc1 | Self::Rgb8 | Self::Srgb8 => GL_RGB,
            Self::Rgba8 | Self::Srgba8 | Self::Rgb8A1 | Self::Srgb8A1 => GL_RGBA,
            Self::R11 | Self::SignedR11 => GL_RED,
            Self::Rg11 | Self::SignedRg11 => GL_RG,
        }
    }

    /// Returns the encoded byte size of a single 4x4 block (`8` or `16`).
    #[must_use]
    #[inline]
    pub const fn block_byte_len(self) -> usize {
        match self {
            Self::Etc1
            | Self::Rgb8
            | Self::Srgb8
            | Self::Rgb8A1
            | Self::Srgb8A1
            | Self::R11
            | Self::SignedR11 => 8,
            Self::Rgba8 | Self::Srgba8 | Self::Rg11 | Self::SignedRg11 => 16,
        }
    }

    /// Returns `true` for sRGB color formats (`Srgb8`, `Srgba8`, `Srgb8A1`).
    #[must_use]
    #[inline]
    pub const fn is_srgb(self) -> bool {
        matches!(self, Self::Srgb8 | Self::Srgba8 | Self::Srgb8A1)
    }

    /// Returns `true` for formats that encode an alpha channel (`Rgba8`, `Srgba8`, `Rgb8A1`, `Srgb8A1`).
    #[must_use]
    #[inline]
    pub const fn has_alpha(self) -> bool {
        matches!(
            self,
            Self::Rgba8 | Self::Srgba8 | Self::Rgb8A1 | Self::Srgb8A1
        )
    }

    /// Returns `true` for 1-bit punch-through alpha formats (`Rgb8A1`, `Srgb8A1`).
    #[must_use]
    #[inline]
    pub const fn is_punchthrough_alpha(self) -> bool {
        matches!(self, Self::Rgb8A1 | Self::Srgb8A1)
    }

    /// Returns `true` for formats with an 8-byte EAC alpha block (`Rgba8`, `Srgba8`).
    #[must_use]
    #[inline]
    pub const fn has_eac_alpha(self) -> bool {
        matches!(self, Self::Rgba8 | Self::Srgba8)
    }

    /// Returns `true` for 11-bit EAC scalar/dual-channel formats (`R11`, `SignedR11`, `Rg11`, `SignedRg11`).
    #[must_use]
    #[inline]
    pub const fn is_r11_family(self) -> bool {
        matches!(
            self,
            Self::R11 | Self::SignedR11 | Self::Rg11 | Self::SignedRg11
        )
    }

    /// Returns `true` for signed 11-bit EAC formats (`SignedR11`, `SignedRg11`).
    #[must_use]
    #[inline]
    pub const fn is_signed(self) -> bool {
        matches!(self, Self::SignedR11 | Self::SignedRg11)
    }

    /// Returns the logical channel count (`1`, `2`, `3`, or `4`).
    #[must_use]
    #[inline]
    pub const fn channel_count(self) -> usize {
        match self {
            Self::R11 | Self::SignedR11 => 1,
            Self::Rg11 | Self::SignedRg11 => 2,
            Self::Etc1 | Self::Rgb8 | Self::Srgb8 => 3,
            Self::Rgba8 | Self::Srgba8 | Self::Rgb8A1 | Self::Srgb8A1 => 4,
        }
    }

    /// Returns the canonical `EtcTool`-compatible format name.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Etc1 => "ETC1",
            Self::Rgb8 => "RGB8",
            Self::Srgb8 => "SRGB8",
            Self::Rgba8 => "RGBA8",
            Self::Srgba8 => "SRGBA8",
            Self::Rgb8A1 => "RGB8A1",
            Self::Srgb8A1 => "SRGB8A1",
            Self::R11 => "R11",
            Self::SignedR11 => "SIGNED_R11",
            Self::Rg11 => "RG11",
            Self::SignedRg11 => "SIGNED_RG11",
        }
    }
}

impl fmt::Display for TextureFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.canonical_name())
    }
}

impl FromStr for TextureFormat {
    type Err = EncodeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let norm: String = s
            .trim()
            .chars()
            .map(|c| {
                if c == '-' {
                    '_'
                } else {
                    c.to_ascii_lowercase()
                }
            })
            .collect();
        match norm.as_str() {
            "etc1" | "etc1_rgb8" | "etc1_rgb8_oes" | "gl_etc1_rgb8_oes" => Ok(Self::Etc1),
            "rgb8" | "etc2_rgb8" | "etc2_rgb" | "rgb" | "gl_compressed_rgb8_etc2" => Ok(Self::Rgb8),
            "srgb8" | "etc2_srgb8" | "srgb" | "gl_compressed_srgb8_etc2" => Ok(Self::Srgb8),
            "rgba8"
            | "etc2_rgba8"
            | "rgba8_eac"
            | "etc2_rgba8_eac"
            | "gl_compressed_rgba8_etc2_eac" => Ok(Self::Rgba8),
            "srgba8"
            | "srgb8_alpha8"
            | "srgb8_a8"
            | "etc2_srgba8"
            | "srgba8_eac"
            | "etc2_srgb8_alpha8_eac"
            | "gl_compressed_srgb8_alpha8_etc2_eac" => Ok(Self::Srgba8),
            "rgb8a1"
            | "rgb8_a1"
            | "etc2_rgb8a1"
            | "etc2_rgb8_a1"
            | "rgb8_punchthrough_alpha1"
            | "etc2_rgb8_punchthrough_alpha1"
            | "gl_compressed_rgb8_punchthrough_alpha1_etc2" => Ok(Self::Rgb8A1),
            "srgb8a1"
            | "srgb8_a1"
            | "srgba1"
            | "etc2_srgb8a1"
            | "etc2_srgb8_a1"
            | "srgb8_punchthrough_alpha1"
            | "etc2_srgb8_punchthrough_alpha1"
            | "gl_compressed_srgb8_punchthrough_alpha1_etc2" => Ok(Self::Srgb8A1),
            "r11" | "eac_r11" | "r11_eac" | "unsigned_r11" | "gl_compressed_r11_eac" => {
                Ok(Self::R11)
            }
            "signed_r11"
            | "sr11"
            | "r11_snorm"
            | "eac_signed_r11"
            | "signed_r11_eac"
            | "gl_compressed_signed_r11_eac" => Ok(Self::SignedR11),
            "rg11" | "eac_rg11" | "rg11_eac" | "unsigned_rg11" | "gl_compressed_rg11_eac" => {
                Ok(Self::Rg11)
            }
            "signed_rg11"
            | "srg11"
            | "rg11_snorm"
            | "eac_signed_rg11"
            | "signed_rg11_eac"
            | "gl_compressed_signed_rg11_eac" => Ok(Self::SignedRg11),
            _ => Err(EncodeError::UnsupportedFormat {
                format: s.trim().to_owned(),
            }),
        }
    }
}

/// Exact 256-entry IEC 61966-2-1 sRGB-to-linear `f32` lookup table.
///
/// For `v in 0..=255`, `c = v / 255.0`:
/// - `c / 12.92` if `c <= 0.04045`
/// - `((c + 0.055) / 1.055)^2.4` otherwise.
#[allow(clippy::excessive_precision)]
pub const SRGB_TO_LINEAR_F32: [f32; 256] = [
    0.0,
    0.000_303_527,
    0.000_607_054,
    0.000_910_581,
    0.001_214_108,
    0.001_517_635,
    0.001_821_162,
    0.002_124_688_8,
    0.002_428_216,
    0.002_731_742_8,
    0.003_035_27,
    0.003_346_535_8,
    0.003_676_507_4,
    0.004_024_717,
    0.004_391_442,
    0.004_776_953_3,
    0.005_181_516_5,
    0.005_605_391_7,
    0.006_048_833,
    0.006_512_090_6,
    0.006_995_41,
    0.007_499_032,
    0.008_023_193,
    0.008_568_126,
    0.009_134_059,
    0.009_721_218,
    0.010_329_823,
    0.010_960_094,
    0.011_612_245,
    0.012_286_488,
    0.012_983_033,
    0.013_702_083,
    0.014_443_844,
    0.015_208_514,
    0.015_996_294,
    0.016_807_375,
    0.017_641_954,
    0.018_500_22,
    0.019_382_361,
    0.020_288_562,
    0.021_219_01,
    0.022_173_885,
    0.023_153_366,
    0.024_157_632,
    0.025_186_86,
    0.026_241_222,
    0.027_320_892,
    0.028_426_04,
    0.029_556_835,
    0.030_713_445,
    0.031_896_032,
    0.033_104_766,
    0.034_339_808,
    0.035_601_314,
    0.036_889_45,
    0.038_204_372,
    0.039_546_236,
    0.040_915_2,
    0.042_311_41,
    0.043_735_03,
    0.045_186_203,
    0.046_665_087,
    0.048_171_826,
    0.049_706_567,
    0.051_269_457,
    0.052_860_647,
    0.054_480_277,
    0.056_128_49,
    0.057_805_43,
    0.059_511_237,
    0.061_246_052,
    0.063_010_015,
    0.064_803_265,
    0.066_625_94,
    0.068_478_17,
    0.070_360_094,
    0.072_271_854,
    0.074_213_57,
    0.076_185_38,
    0.078_187_42,
    0.080_219_82,
    0.082_282_71,
    0.084_376_21,
    0.086_500_46,
    0.088_655_58,
    0.090_841_71,
    0.093_058_966,
    0.095_307_47,
    0.097_587_35,
    0.099_898_726,
    0.102_241_73,
    0.104_616_486,
    0.107_023_105,
    0.109_461_71,
    0.111_932_43,
    0.114_435_375,
    0.116_970_666,
    0.119_538_43,
    0.122_138_776,
    0.124_771_82,
    0.127_437_68,
    0.130_136_47,
    0.132_868_32,
    0.135_633_33,
    0.138_431_61,
    0.141_263_29,
    0.144_128_47,
    0.147_027_27,
    0.149_959_79,
    0.152_926_15,
    0.155_926_47,
    0.158_960_83,
    0.162_029_37,
    0.165_132_2,
    0.168_269_4,
    0.171_441_11,
    0.174_647_4,
    0.177_888_42,
    0.181_164_25,
    0.184_474_99,
    0.187_820_78,
    0.191_201_69,
    0.194_617_84,
    0.198_069_32,
    0.201_556_25,
    0.205_078_74,
    0.208_636_87,
    0.212_230_76,
    0.215_860_5,
    0.219_526_2,
    0.223_227_96,
    0.226_965_87,
    0.230_740_06,
    0.234_550_58,
    0.238_397_57,
    0.242_281_12,
    0.246_201_32,
    0.250_158_28,
    0.254_152_09,
    0.258_182_85,
    0.262_250_66,
    0.266_355_6,
    0.270_497_8,
    0.274_677_3,
    0.278_894_28,
    0.283_148_74,
    0.287_440_84,
    0.291_770_64,
    0.296_138_26,
    0.300_543_79,
    0.304_987_3,
    0.309_468_92,
    0.313_988_72,
    0.318_546_77,
    0.323_143_2,
    0.327_778_1,
    0.332_451_52,
    0.337_163_63,
    0.341_914_42,
    0.346_704_07,
    0.351_532_6,
    0.356_400_13,
    0.361_306_8,
    0.366_252_6,
    0.371_237_7,
    0.376_262_13,
    0.381_326_02,
    0.386_429_43,
    0.391_572_48,
    0.396_755_22,
    0.401_977_78,
    0.407_240_2,
    0.412_542_6,
    0.417_885_07,
    0.423_267_66,
    0.428_690_5,
    0.434_153_65,
    0.439_657_18,
    0.445_201_2,
    0.450_785_8,
    0.456_411_03,
    0.462_077,
    0.467_783_8,
    0.473_531_5,
    0.479_320_17,
    0.485_149_95,
    0.491_020_86,
    0.496_932_98,
    0.502_886_5,
    0.508_881_33,
    0.514_917_7,
    0.520_995_56,
    0.527_115_1,
    0.533_276_4,
    0.539_479_5,
    0.545_724_45,
    0.552_011_43,
    0.558_340_4,
    0.564_711_5,
    0.571_124_85,
    0.577_580_45,
    0.584_078_43,
    0.590_618_85,
    0.597_201_76,
    0.603_827_36,
    0.610_495_57,
    0.617_206_6,
    0.623_960_4,
    0.630_757_15,
    0.637_596_85,
    0.644_479_7,
    0.651_405_63,
    0.658_374_85,
    0.665_387_3,
    0.672_443_15,
    0.679_542_5,
    0.686_685_3,
    0.693_871_74,
    0.701_101_9,
    0.708_375_75,
    0.715_693_5,
    0.723_055_1,
    0.730_460_76,
    0.737_910_4,
    0.745_404_2,
    0.752_942_2,
    0.760_524_5,
    0.768_151_16,
    0.775_822_2,
    0.783_537_8,
    0.791_297_9,
    0.799_102_7,
    0.806_952_24,
    0.814_846_6,
    0.822_785_74,
    0.830_769_9,
    0.838_799,
    0.846_873_2,
    0.854_992_6,
    0.863_157_2,
    0.871_367_1,
    0.879_622_4,
    0.887_923_1,
    0.896_269_4,
    0.904_661_2,
    0.913_098_63,
    0.921_581_86,
    0.930_110_9,
    0.938_685_7,
    0.947_306_5,
    0.955_973_3,
    0.964_686_3,
    0.973_445_3,
    0.982_250_57,
    0.991_102_1,
    1.0,
];

/// Converts an 8-bit sRGB component value into exact IEC 61966-2-1 linear light in `[0.0, 1.0]`.
#[must_use]
#[inline]
pub const fn srgb_u8_to_linear_f32(v: u8) -> f32 {
    SRGB_TO_LINEAR_F32[v as usize]
}

/// Exact 14-bit fixed-point linear-light lookup table: `round(L(v) * 16383.0)` in `0..=16383`.
///
/// Provably overflow-free in `u64` SSE evaluation:
/// `16 * 255 * 10_000 * 16383^2 = 1.095e16 << u64::MAX (1.844e19)`.
pub(crate) const SRGB_TO_LIN14: [i32; 256] = [
    0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 66, 72, 78, 85, 92, 99, 107, 115, 123, 131,
    140, 150, 159, 169, 180, 190, 201, 213, 224, 237, 249, 262, 275, 289, 303, 318, 332, 348, 363,
    379, 396, 413, 430, 448, 466, 484, 503, 523, 542, 563, 583, 604, 626, 648, 670, 693, 717, 740,
    765, 789, 814, 840, 866, 893, 920, 947, 975, 1003, 1032, 1062, 1092, 1122, 1153, 1184, 1216,
    1248, 1281, 1314, 1348, 1382, 1417, 1452, 1488, 1525, 1561, 1599, 1637, 1675, 1714, 1753, 1793,
    1834, 1875, 1916, 1958, 2001, 2044, 2088, 2132, 2177, 2222, 2268, 2314, 2361, 2409, 2457, 2505,
    2555, 2604, 2655, 2705, 2757, 2809, 2861, 2914, 2968, 3022, 3077, 3132, 3188, 3245, 3302, 3360,
    3418, 3477, 3536, 3596, 3657, 3718, 3780, 3843, 3906, 3969, 4034, 4098, 4164, 4230, 4296, 4364,
    4432, 4500, 4569, 4639, 4709, 4780, 4852, 4924, 4997, 5070, 5144, 5219, 5294, 5370, 5447, 5524,
    5602, 5680, 5759, 5839, 5919, 6000, 6082, 6164, 6247, 6331, 6415, 6500, 6586, 6672, 6759, 6846,
    6934, 7023, 7113, 7203, 7294, 7385, 7477, 7570, 7664, 7758, 7853, 7948, 8044, 8141, 8239, 8337,
    8436, 8535, 8636, 8737, 8838, 8941, 9044, 9147, 9252, 9357, 9463, 9569, 9676, 9784, 9893,
    10002, 10112, 10222, 10334, 10446, 10559, 10672, 10786, 10901, 11017, 11133, 11250, 11368,
    11486, 11605, 11725, 11846, 11967, 12089, 12212, 12335, 12460, 12585, 12710, 12837, 12964,
    13092, 13220, 13350, 13480, 13611, 13742, 13874, 14007, 14141, 14276, 14411, 14547, 14684,
    14821, 14959, 15098, 15238, 15378, 15520, 15662, 15804, 15948, 16092, 16237, 16383,
];
