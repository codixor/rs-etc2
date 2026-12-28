//! Exact Khronos KTX v1 writer and reader for all 11 OpenGL ES 3.0 ETC1/ETC2/EAC formats.

use crate::block::Dimensions;
use crate::error::KtxError;
use crate::format::TextureFormat;

pub use crate::format::{GL_COMPRESSED_RGBA8_ETC2_EAC, GL_RGBA};

/// 12-byte Khronos KTX v1 file identifier.
pub const KTX1_MAGIC: [u8; 12] = *b"\xabKTX 11\xbb\r\n\x1a\n";

/// Little-endian KTX v1 endianness marker (`0x04030201`).
pub const KTX1_ENDIAN_LE: u32 = 0x0403_0201;

/// Big-endian KTX v1 endianness marker (`0x01020304`).
pub const KTX1_ENDIAN_BE: u32 = 0x0102_0304;

/// Fixed KTX v1 header byte length (excluding key-value data and mip `imageSize`).
pub const KTX1_HEADER_LEN: usize = 64;

/// Parsed single-mip ETC1/ETC2/EAC texture extracted from a KTX v1 file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KtxTexture {
    /// OpenGL ES 3.0 compressed texture format.
    pub format: TextureFormat,
    /// Image dimensions.
    pub dims: Dimensions,
    /// Raw mip-0 compressed block bytes (`ceil(w/4) * ceil(h/4) * format.block_byte_len()`).
    pub blocks: Vec<u8>,
}

/// Serializes mip-0 compressed blocks of any supported [`TextureFormat`] into an exact
/// Khronos KTX v1 byte vector.
///
/// Emits `bytesOfKeyValueData = 0`, `numberOfFaces = 1`, `numberOfMipmapLevels = 1`,
/// `glInternalFormat = format.gl_internal_format()`, and
/// `glBaseInternalFormat = format.gl_base_internal_format()`.
///
/// # Errors
/// Returns [`KtxError::ImageSizeMismatch`] if `blocks.len() != dims.encoded_byte_len_for(format)`,
/// or [`KtxError::PayloadTooLarge`] if `blocks.len() > u32::MAX` or total buffer length overflows.
pub fn write_ktx_v1_format(
    format: TextureFormat,
    dims: Dimensions,
    blocks: &[u8],
) -> Result<Vec<u8>, KtxError> {
    let expected = dims.encoded_byte_len_for(format);
    if blocks.len() != expected {
        return Err(KtxError::ImageSizeMismatch {
            expected,
            actual: blocks.len(),
        });
    }
    let image_size = u32::try_from(blocks.len())
        .map_err(|_| KtxError::PayloadTooLarge { size: blocks.len() })?;
    let total_len = KTX1_HEADER_LEN
        .checked_add(4)
        .and_then(|n| n.checked_add(blocks.len()))
        .filter(|&len| isize::try_from(len).is_ok())
        .ok_or(KtxError::PayloadTooLarge { size: blocks.len() })?;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&KTX1_MAGIC);
    out.extend_from_slice(&KTX1_ENDIAN_LE.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // glType
    out.extend_from_slice(&1u32.to_le_bytes()); // glTypeSize
    out.extend_from_slice(&0u32.to_le_bytes()); // glFormat
    out.extend_from_slice(&format.gl_internal_format().to_le_bytes());
    out.extend_from_slice(&format.gl_base_internal_format().to_le_bytes());
    out.extend_from_slice(&dims.width().to_le_bytes());
    out.extend_from_slice(&dims.height().to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // pixelDepth
    out.extend_from_slice(&0u32.to_le_bytes()); // numberOfArrayElements
    out.extend_from_slice(&1u32.to_le_bytes()); // numberOfFaces
    out.extend_from_slice(&1u32.to_le_bytes()); // numberOfMipmapLevels
    out.extend_from_slice(&0u32.to_le_bytes()); // bytesOfKeyValueData
    out.extend_from_slice(&image_size.to_le_bytes());
    out.extend_from_slice(blocks);
    Ok(out)
}

/// Serializes mip-0 `ETC2_RGBA8_EAC` blocks into an exact Khronos KTX v1 byte vector.
///
/// Equivalent to [`write_ktx_v1_format`] with [`TextureFormat::Rgba8`].
///
/// # Errors
/// Returns [`KtxError::ImageSizeMismatch`] or [`KtxError::PayloadTooLarge`].
pub fn write_ktx_v1(dims: Dimensions, blocks: &[u8]) -> Result<Vec<u8>, KtxError> {
    write_ktx_v1_format(TextureFormat::Rgba8, dims, blocks)
}

#[inline]
fn read_u32(bytes: &[u8], off: usize, big_endian: bool) -> Result<u32, KtxError> {
    let end = off.checked_add(4).ok_or(KtxError::DimensionsOverflow)?;
    let slice = bytes.get(off..end).ok_or(KtxError::Truncated {
        expected: end,
        actual: bytes.len(),
    })?;
    let arr: [u8; 4] = [slice[0], slice[1], slice[2], slice[3]];
    Ok(if big_endian {
        u32::from_be_bytes(arr)
    } else {
        u32::from_le_bytes(arr)
    })
}

/// Parses a KTX v1 buffer containing a 2D single-face texture in any of the 11 OpenGL ES 3.0
/// ETC1/ETC2/EAC formats and extracts mip 0.
///
/// Validates `glType == 0`, `glFormat == 0`, recognized `glInternalFormat`, matching
/// `glBaseInternalFormat`, `pixelDepth == 0`, `numberOfArrayElements == 0`, `numberOfFaces == 1`,
/// and exact `imageSize == dims.encoded_byte_len_for(format)`.
///
/// # Errors
/// Returns a [`KtxError`] on truncated, malformed, or unsupported KTX v1 input without panicking.
pub fn read_ktx_v1(bytes: &[u8]) -> Result<KtxTexture, KtxError> {
    if bytes.len() < KTX1_HEADER_LEN + 4 {
        return Err(KtxError::Truncated {
            expected: KTX1_HEADER_LEN + 4,
            actual: bytes.len(),
        });
    }

    if bytes[..12] != KTX1_MAGIC {
        return Err(KtxError::InvalidMagic);
    }

    let endian_raw = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let big_endian = match endian_raw {
        KTX1_ENDIAN_LE => false,
        KTX1_ENDIAN_BE => true,
        other => return Err(KtxError::InvalidEndianness(other)),
    };

    let gl_type = read_u32(bytes, 16, big_endian)?;
    if gl_type != 0 {
        return Err(KtxError::UnsupportedHeaderField {
            field: "glType",
            expected: 0,
            actual: gl_type,
        });
    }

    let gl_format = read_u32(bytes, 24, big_endian)?;
    if gl_format != 0 {
        return Err(KtxError::UnsupportedHeaderField {
            field: "glFormat",
            expected: 0,
            actual: gl_format,
        });
    }

    let gl_internal_format = read_u32(bytes, 28, big_endian)?;
    let format = TextureFormat::from_gl_internal_format(gl_internal_format)
        .ok_or(KtxError::UnsupportedFormat { gl_internal_format })?;

    let gl_base_internal_format = read_u32(bytes, 32, big_endian)?;
    let expected_base = format.gl_base_internal_format();
    if gl_base_internal_format != expected_base {
        return Err(KtxError::UnsupportedHeaderField {
            field: "glBaseInternalFormat",
            expected: expected_base,
            actual: gl_base_internal_format,
        });
    }

    let width = read_u32(bytes, 36, big_endian)?;
    let height = read_u32(bytes, 40, big_endian)?;
    let dims = Dimensions::new(width, height).map_err(|err| match err {
        crate::error::EncodeError::InvalidDimensions { width, height } => {
            KtxError::InvalidDimensions { width, height }
        }
        _ => KtxError::DimensionsOverflow,
    })?;

    let pixel_depth = read_u32(bytes, 44, big_endian)?;
    if pixel_depth != 0 {
        return Err(KtxError::UnsupportedHeaderField {
            field: "pixelDepth",
            expected: 0,
            actual: pixel_depth,
        });
    }

    let array_elements = read_u32(bytes, 48, big_endian)?;
    if array_elements != 0 {
        return Err(KtxError::UnsupportedHeaderField {
            field: "numberOfArrayElements",
            expected: 0,
            actual: array_elements,
        });
    }

    let faces = read_u32(bytes, 52, big_endian)?;
    if faces != 1 {
        return Err(KtxError::UnsupportedHeaderField {
            field: "numberOfFaces",
            expected: 1,
            actual: faces,
        });
    }

    let kv_bytes = usize::try_from(read_u32(bytes, 60, big_endian)?)
        .map_err(|_| KtxError::DimensionsOverflow)?;
    let img_sz_off = KTX1_HEADER_LEN
        .checked_add(kv_bytes)
        .ok_or(KtxError::DimensionsOverflow)?;
    let data_off = img_sz_off
        .checked_add(4)
        .ok_or(KtxError::DimensionsOverflow)?;

    if data_off > bytes.len() {
        return Err(KtxError::Truncated {
            expected: data_off,
            actual: bytes.len(),
        });
    }

    let image_size = usize::try_from(read_u32(bytes, img_sz_off, big_endian)?)
        .map_err(|_| KtxError::DimensionsOverflow)?;
    let data_end = data_off
        .checked_add(image_size)
        .ok_or(KtxError::DimensionsOverflow)?;
    if data_end > bytes.len() {
        return Err(KtxError::Truncated {
            expected: data_end,
            actual: bytes.len(),
        });
    }

    let expected_size = dims.encoded_byte_len_for(format);
    if image_size != expected_size {
        return Err(KtxError::ImageSizeMismatch {
            expected: expected_size,
            actual: image_size,
        });
    }

    Ok(KtxTexture {
        format,
        dims,
        blocks: bytes[data_off..data_end].to_vec(),
    })
}
