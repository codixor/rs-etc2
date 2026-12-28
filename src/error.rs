//! Error types for ETC2 encoding, decoding, and KTX v1 container parsing.

use thiserror::Error;

/// Errors produced by ETC2 encoding and decoding APIs.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EncodeError {
    /// Image dimensions must be at least `1x1`.
    #[error("invalid image dimensions {width}x{height}: width and height must be >= 1")]
    InvalidDimensions {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },

    /// Image dimensions overflow buffer size arithmetic.
    #[error("image dimensions {width}x{height} overflow size calculations")]
    DimensionsOverflow {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },

    /// Input slice length does not match the expected byte size for the given dimensions.
    #[error("input buffer length mismatch: expected {expected} bytes, got {actual}")]
    InputSizeMismatch {
        /// Expected byte length.
        expected: usize,
        /// Actual provided byte length.
        actual: usize,
    },

    /// Output slice length does not match the expected byte size for the given dimensions.
    #[error("output buffer length mismatch: expected {expected} bytes, got {actual}")]
    OutputSizeMismatch {
        /// Expected byte length.
        expected: usize,
        /// Actual provided byte length.
        actual: usize,
    },

    /// Effort value is outside the supported `0..=100` range.
    #[error("invalid effort {effort}: must be in 0..=100")]
    InvalidEffort {
        /// Out-of-range effort value.
        effort: u8,
    },

    /// Constructing a dedicated worker thread pool failed.
    #[error("failed to construct worker thread pool: {0}")]
    ThreadPoolBuild(String),

    /// Requested texture format is unknown or unsupported for this operation.
    #[error("unsupported texture format '{format}'")]
    UnsupportedFormat {
        /// The unrecognized or mismatched format identifier.
        format: String,
    },

    /// Requested error metric is unknown or unsupported.
    #[error("unsupported error metric '{metric}'")]
    UnsupportedMetric {
        /// The unrecognized error metric identifier.
        metric: String,
    },

    /// An async codec task was cancelled before completion.
    #[error("async codec task was cancelled before completion")]
    TaskCancelled,

    /// An async codec worker panicked before returning a result.
    #[error("async codec worker panicked before returning a result")]
    TaskPanicked,
}

/// Errors produced when reading or writing KTX v1 files.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum KtxError {
    /// Input KTX byte buffer ended prematurely.
    #[error("truncated KTX v1 input: expected at least {expected} bytes, got {actual}")]
    Truncated {
        /// Minimum required byte length.
        expected: usize,
        /// Actual buffer length.
        actual: usize,
    },

    /// File does not begin with the 12-byte KTX v1 identifier.
    #[error("invalid KTX v1 magic identifier")]
    InvalidMagic,

    /// Endianness field was neither `0x04030201` (LE) nor `0x01020304` (BE).
    #[error("invalid KTX v1 endianness marker: 0x{0:08X}")]
    InvalidEndianness(u32),

    /// Texture internal format is not a supported OpenGL ES 3.0 ETC1/ETC2/EAC format.
    #[error(
        "unsupported KTX v1 internal format 0x{gl_internal_format:04X}: expected an OpenGL ES 3.0 ETC1/ETC2/EAC compressed format"
    )]
    UnsupportedFormat {
        /// The `glInternalFormat` value found in the header.
        gl_internal_format: u32,
    },

    /// A KTX v1 header field has an unsupported value for a 2D single-face compressed texture.
    #[error("unsupported KTX v1 header field `{field}`: expected {expected}, got {actual}")]
    UnsupportedHeaderField {
        /// Header field name.
        field: &'static str,
        /// Expected value.
        expected: u32,
        /// Actual value found in the header.
        actual: u32,
    },

    /// Width or height is zero.
    #[error("invalid KTX v1 texture dimensions {width}x{height}")]
    InvalidDimensions {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },

    /// Texture dimensions or header offsets overflow size arithmetic.
    #[error("KTX v1 header dimensions or offset overflow")]
    DimensionsOverflow,

    /// Encoded block payload length does not match the dimensions.
    #[error("KTX v1 imageSize mismatch: expected {expected} bytes, got {actual}")]
    ImageSizeMismatch {
        /// Expected mip-0 byte length (`ceil(w/4) * ceil(h/4) * format.block_byte_len()`).
        expected: usize,
        /// Actual byte length found or supplied.
        actual: usize,
    },

    /// Encoded payload exceeds KTX v1's 32-bit `imageSize` limit.
    #[error("KTX v1 image payload of {size} bytes exceeds u32::MAX")]
    PayloadTooLarge {
        /// Byte size of the payload.
        size: usize,
    },
}
