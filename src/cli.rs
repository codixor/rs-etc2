//! Command-line interface for `etctool-rs`:
//! - Drop-in `EtcTool` compatibility mode supporting all 11 OpenGL ES 3.0 formats, all 6 error
//!   metrics, `-stats`, and `-decode <out.png>`
//! - `decode <in.ktx> -o <out.png> [--stats]` subcommand for all 11 KTX v1 formats
//! - Zero-overhead raw RGBA8 streaming mode (`etctool-rs raw --width W --height H --format FMT ...`)

use std::ffi::OsString;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::str::FromStr;

use clap::{Args, Parser, Subcommand};

use crate::block::{Dimensions, ErrorMetric};
use crate::decode::decode_format_rgba8;
use crate::format::TextureFormat;
use crate::ktx::{read_ktx_v1, write_ktx_v1_format};
use crate::{Effort, EncodeOptions, EncodeStats, RgbMode, classify_rgb_block_mode, encode_format};

/// Maximum decoded or streamed RGBA8 image byte budget accepted by the CLI (`512 MiB`).
///
/// Prevents untrusted PNG headers, KTX files, or raw dimensions from triggering OOM aborts.
pub const MAX_IMAGE_BYTES: usize = 512 * 1024 * 1024;

/// Maximum KTX v1 input file size accepted by `decode` (`256 MiB`).
const MAX_KTX_BYTES: u64 = 256 * 1024 * 1024;

/// Maximum explicit worker thread count accepted by CLI `-jobs` / `--jobs`.
pub const MAX_CLI_JOBS: usize = 1024;

/// Parses integer or floating-point effort strings (e.g. `"40"` or `"40.0"`) in `0..=100`.
fn parse_effort(raw: &str) -> Result<Effort, String> {
    let parsed: f64 = raw
        .trim()
        .parse()
        .map_err(|_| format!("invalid effort '{raw}': expected a number in 0..=100"))?;
    if !parsed.is_finite() || !(0.0..=100.0).contains(&parsed) {
        return Err(format!("effort '{raw}' out of range: must be in 0..=100"));
    }
    let rounded = parsed.round() as u8;
    Effort::new(rounded).map_err(|e| e.to_string())
}

/// Parses bounded worker thread count (`0` = auto, `1..=MAX_CLI_JOBS`).
fn parse_jobs(raw: &str) -> Result<usize, String> {
    let parsed: usize = raw
        .trim()
        .parse()
        .map_err(|_| format!("invalid jobs '{raw}': expected integer in 0..={MAX_CLI_JOBS}"))?;
    if parsed > MAX_CLI_JOBS {
        return Err(format!(
            "jobs '{parsed}' exceeds maximum allowed worker count ({MAX_CLI_JOBS})"
        ));
    }
    Ok(parsed)
}

/// Parses any of the 11 supported OpenGL ES 3.0 texture formats and `EtcTool` aliases.
fn parse_format(raw: &str) -> Result<TextureFormat, String> {
    TextureFormat::from_str(raw).map_err(|e| {
        format!(
            "{e}: expected one of ETC1, RGB8, SRGB8, RGBA8, SRGBA8, RGB8A1, SRGB8A1, R11, SIGNED_R11, RG11, SIGNED_RG11"
        )
    })
}

/// Parses metric names (`rec709-alpha`, `rec709`, `rgba`, `rgbx`, `numeric`, `rgb`, `normalxyz`).
fn parse_metric(raw: &str) -> Result<ErrorMetric, String> {
    ErrorMetric::from_str(raw).map_err(|e| {
        format!("{e}: expected one of rec709-alpha, rec709, rgba, rgbx, numeric, rgb, normalxyz")
    })
}

/// Maps a standalone legacy `EtcTool` single-dash flag to `(long_flag, takes_value)`.
fn map_legacy_flag(flag: &str) -> Option<(&'static str, bool)> {
    match flag {
        "-format" => Some(("--format", true)),
        "-effort" => Some(("--effort", true)),
        "-jobs" => Some(("--jobs", true)),
        "-output" => Some(("--output", true)),
        "-errormetric" | "-metric" => Some(("--metric", true)),
        "-mipmaps" => Some(("--mipmaps", true)),
        "-decode" => Some(("--decode", true)),
        "-verbose" => Some(("--verbose", false)),
        "-stats" => Some(("--stats", false)),
        _ => None,
    }
}

/// Returns `true` if a non-legacy CLI flag consumes the next argv token as its value.
fn is_value_taking_flag(flag: &str) -> bool {
    matches!(
        flag,
        "-o" | "--output"
            | "-i"
            | "--input"
            | "--format"
            | "--effort"
            | "-j"
            | "--jobs"
            | "--metric"
            | "--mipmaps"
            | "--decode"
            | "--width"
            | "--height"
    )
}

/// Normalizes known legacy single-dash `EtcTool` flags (e.g. `-format`, `-effort`, `-jobs`,
/// `-output`, `-errormetric`, `-decode`, `-stats`, and `-<flag>=<val>` forms) to `--` long flags
/// before handing argv to `clap`.
///
/// Tracks value-taking flags so option values that look like flags (e.g. `-output -verbose`)
/// are passed through untouched.
#[must_use]
pub fn normalize_legacy_args<I, S>(args: I) -> Vec<OsString>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let mut out = Vec::new();
    let mut passthrough = false;
    let mut expect_value = false;

    for (idx, item) in args.into_iter().enumerate() {
        let os = item.into();
        if idx == 0 || passthrough {
            out.push(os);
            continue;
        }
        if expect_value {
            expect_value = false;
            out.push(os);
            continue;
        }
        if let Some(s) = os.to_str() {
            if s == "--" {
                passthrough = true;
                out.push(os);
                continue;
            }
            if let Some((flag_part, val_part)) = s.split_once('=')
                && let Some((long_flag, true)) = map_legacy_flag(flag_part)
            {
                let mut combined = String::with_capacity(long_flag.len() + 1 + val_part.len());
                combined.push_str(long_flag);
                combined.push('=');
                combined.push_str(val_part);
                out.push(OsString::from(combined));
                continue;
            }
            if let Some((long_flag, takes_val)) = map_legacy_flag(s) {
                expect_value = takes_val;
                out.push(OsString::from(long_flag));
                continue;
            }
            if is_value_taking_flag(s) {
                expect_value = true;
                out.push(os);
                continue;
            }
        }
        out.push(os);
    }
    out
}

#[derive(Parser, Debug)]
#[command(
    name = "etctool-rs",
    version,
    about = "Pure-Rust OpenGL ES 3.0 ETC1/ETC2/EAC encoder & decoder (EtcTool-compatible + raw RGBA8 streaming)",
    args_conflicts_with_subcommands = true
)]
struct RootCli {
    #[command(subcommand)]
    command: Option<Command>,

    /// Input PNG file path (`EtcTool` compatibility mode).
    input: Option<PathBuf>,

    /// Target texture format (all 11 ES 3.0 formats: `ETC1`, `RGB8`, `SRGB8`, `RGBA8`, `SRGBA8`,
    /// `RGB8A1`, `SRGB8A1`, `R11`, `SIGNED_R11`, `RG11`, `SIGNED_RG11`).
    #[arg(long = "format", default_value = "RGBA8", value_parser = parse_format)]
    format: TextureFormat,

    /// Compression effort in `0..=100` (integer or float, e.g. `40` or `40.0`).
    #[arg(long = "effort", default_value = "40", value_parser = parse_effort)]
    effort: Effort,

    /// Number of worker threads (`0` = auto, `1` = sequential, max `1024`).
    #[arg(short = 'j', long = "jobs", default_value = "0", value_parser = parse_jobs)]
    jobs: usize,

    /// Error metric (`rec709-alpha`, `rec709`, `rgba`, `rgbx`, `numeric`, `rgb`, `normalxyz`).
    #[arg(long = "metric", default_value = "rec709-alpha", value_parser = parse_metric)]
    metric: ErrorMetric,

    /// Mipmap count (`1` only).
    #[arg(long = "mipmaps", default_value_t = 1)]
    mipmaps: u32,

    /// Output KTX v1 file path.
    #[arg(short = 'o', long = "output")]
    output: Option<PathBuf>,

    /// Optional output PNG path for decoded preview (`-decode <out.png>`).
    #[arg(long = "decode")]
    decode: Option<PathBuf>,

    /// Emit block mode and PSNR/quality statistics to stderr.
    #[arg(long = "stats")]
    stats: bool,

    /// Emit block mode statistics to stderr.
    #[arg(short = 'v', long = "verbose")]
    verbose: bool,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Encode raw packed RGBA8 bytes directly to raw compressed ETC1/ETC2/EAC blocks.
    Raw(RawArgs),
    /// Decode a KTX v1 file (any of the 11 ES 3.0 ETC1/ETC2/EAC formats) to an RGBA8 PNG.
    Decode(DecodeArgs),
}

#[derive(Args, Debug)]
struct RawArgs {
    /// Image width in pixels (`>= 1`).
    #[arg(long)]
    width: u32,

    /// Image height in pixels (`>= 1`).
    #[arg(long)]
    height: u32,

    /// Target texture format (default `RGBA8`).
    #[arg(long = "format", default_value = "RGBA8", value_parser = parse_format)]
    format: TextureFormat,

    /// Compression effort in `0..=100` (integer or float, e.g. `40` or `40.0`).
    #[arg(long, default_value = "40", value_parser = parse_effort)]
    effort: Effort,

    /// Number of worker threads (`0` = auto, `1` = sequential, max `1024`).
    #[arg(short = 'j', long, default_value = "0", value_parser = parse_jobs)]
    jobs: usize,

    /// Error metric (`rec709-alpha`, `rec709`, `rgba`, `rgbx`, `numeric`, `rgb`, `normalxyz`).
    #[arg(long, default_value = "rec709-alpha", value_parser = parse_metric)]
    metric: ErrorMetric,

    /// Input raw RGBA8 file path, or `-` / omitted for stdin.
    #[arg(short = 'i', long)]
    input: Option<PathBuf>,

    /// Output raw compressed block file path, or `-` / omitted for stdout.
    #[arg(short = 'o', long)]
    output: Option<PathBuf>,

    /// Emit block mode and PSNR statistics to stderr.
    #[arg(long = "stats")]
    stats: bool,

    /// Emit block mode statistics to stderr.
    #[arg(short = 'v', long)]
    verbose: bool,
}

#[derive(Args, Debug)]
struct DecodeArgs {
    /// Input KTX v1 file path.
    input: PathBuf,

    /// Output RGBA8 PNG file path.
    #[arg(short = 'o', long = "output")]
    output: PathBuf,

    /// Emit format, dimensions, and block mode histogram to stderr.
    #[arg(long = "stats")]
    stats: bool,
}

/// Decodes any valid PNG file (RGB, RGBA, Grayscale, `GrayscaleAlpha`, Indexed + tRNS, 1..16-bit)
/// into tightly packed RGBA8 bytes and validated [`Dimensions`], enforcing [`MAX_IMAGE_BYTES`]
/// before allocating frame buffers.
///
/// # Errors
/// Returns an error string on I/O, malformed PNG, unsupported bit depth, dimension overflow,
/// or allocation limit violations.
pub fn decode_png_to_rgba8(path: &Path) -> Result<(Vec<u8>, Dimensions), String> {
    let file =
        File::open(path).map_err(|e| format!("failed to open PNG '{}': {e}", path.display()))?;
    let bounded = file.take((MAX_IMAGE_BYTES as u64).saturating_add(1));
    let mut decoder = png::Decoder::new(BufReader::new(bounded));
    decoder.set_limits(png::Limits {
        bytes: 64 * 1024 * 1024,
    });
    decoder.set_transformations(
        png::Transformations::EXPAND | png::Transformations::STRIP_16 | png::Transformations::ALPHA,
    );

    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("failed to decode PNG header '{}': {e}", path.display()))?;

    let (hdr_w, hdr_h) = reader.info().size();
    let dims = Dimensions::new(hdr_w, hdr_h)
        .map_err(|e| format!("invalid PNG dimensions '{hdr_w}x{hdr_h}': {e}"))?;
    if dims.rgba_byte_len() > MAX_IMAGE_BYTES {
        return Err(format!(
            "PNG '{}': decoded RGBA8 size {} bytes ({hdr_w}x{hdr_h}) exceeds maximum allowed {MAX_IMAGE_BYTES} bytes",
            path.display(),
            dims.rgba_byte_len()
        ));
    }

    let output_len = reader.output_buffer_size();
    if output_len > MAX_IMAGE_BYTES {
        return Err(format!(
            "PNG '{}': frame buffer size {output_len} bytes exceeds maximum allowed {MAX_IMAGE_BYTES} bytes",
            path.display()
        ));
    }

    let mut buf = Vec::new();
    buf.try_reserve_exact(output_len)
        .map_err(|e| format!("failed to allocate {output_len}-byte PNG buffer: {e}"))?;
    buf.resize(output_len, 0);

    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("failed to decode PNG frame '{}': {e}", path.display()))?;
    if info.bit_depth != png::BitDepth::Eight {
        return Err(format!(
            "unexpected transformed PNG bit depth {:?}: expected 8-bit",
            info.bit_depth
        ));
    }
    if info.width != dims.width() || info.height != dims.height() {
        return Err(format!(
            "PNG frame dimensions {}x{} do not match header {}x{}",
            info.width,
            info.height,
            dims.width(),
            dims.height()
        ));
    }

    let frame_len = info.buffer_size();
    let px_count = (dims.width() as usize)
        .checked_mul(dims.height() as usize)
        .ok_or_else(|| "PNG pixel count overflow".to_string())?;

    let rgba = match info.color_type {
        png::ColorType::Rgba => {
            if frame_len != dims.rgba_byte_len() || frame_len > buf.len() {
                return Err(format!(
                    "unexpected RGBA PNG frame size: expected {}, got {frame_len}",
                    dims.rgba_byte_len()
                ));
            }
            buf.truncate(frame_len);
            buf
        }
        png::ColorType::Rgb => {
            let frame = buf.get(..frame_len).ok_or_else(|| {
                format!(
                    "PNG frame length {frame_len} exceeds buffer length {}",
                    buf.len()
                )
            })?;
            let expected = px_count.saturating_mul(3);
            if frame.len() != expected {
                return Err(format!(
                    "unexpected RGB PNG frame size: expected {expected}, got {}",
                    frame.len()
                ));
            }
            let mut out = Vec::new();
            out.try_reserve_exact(dims.rgba_byte_len())
                .map_err(|e| format!("failed to allocate RGBA8 buffer: {e}"))?;
            for &[r, g, b] in frame.as_chunks::<3>().0 {
                out.extend_from_slice(&[r, g, b, 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let frame = buf.get(..frame_len).ok_or_else(|| {
                format!(
                    "PNG frame length {frame_len} exceeds buffer length {}",
                    buf.len()
                )
            })?;
            let expected = px_count.saturating_mul(2);
            if frame.len() != expected {
                return Err(format!(
                    "unexpected GrayscaleAlpha PNG frame size: expected {expected}, got {}",
                    frame.len()
                ));
            }
            let mut out = Vec::new();
            out.try_reserve_exact(dims.rgba_byte_len())
                .map_err(|e| format!("failed to allocate RGBA8 buffer: {e}"))?;
            for &[g, a] in frame.as_chunks::<2>().0 {
                out.extend_from_slice(&[g, g, g, a]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let frame = buf.get(..frame_len).ok_or_else(|| {
                format!(
                    "PNG frame length {frame_len} exceeds buffer length {}",
                    buf.len()
                )
            })?;
            if frame.len() != px_count {
                return Err(format!(
                    "unexpected Grayscale PNG frame size: expected {px_count}, got {}",
                    frame.len()
                ));
            }
            let mut out = Vec::new();
            out.try_reserve_exact(dims.rgba_byte_len())
                .map_err(|e| format!("failed to allocate RGBA8 buffer: {e}"))?;
            for &g in frame {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        png::ColorType::Indexed => {
            return Err("PNG indexed color type was not expanded to RGBA".to_string());
        }
    };

    Ok((rgba, dims))
}

/// Writes tightly packed RGBA8 pixels as an 8-bit RGBA PNG file.
///
/// # Errors
/// Returns an error string on buffer length mismatch or I/O / PNG encoding failure.
pub fn write_rgba8_png(path: &Path, rgba: &[u8], dims: Dimensions) -> Result<(), String> {
    if rgba.len() != dims.rgba_byte_len() {
        return Err(format!(
            "RGBA8 buffer length mismatch for {}x{}: expected {}, got {}",
            dims.width(),
            dims.height(),
            dims.rgba_byte_len(),
            rgba.len()
        ));
    }
    let file = File::create(path)
        .map_err(|e| format!("failed to create PNG '{}': {e}", path.display()))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), dims.width(), dims.height());
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|e| format!("failed to write PNG header '{}': {e}", path.display()))?;
    writer
        .write_image_data(rgba)
        .map_err(|e| format!("failed to write PNG image data '{}': {e}", path.display()))?;
    writer
        .finish()
        .map_err(|e| format!("failed to finalize PNG '{}': {e}", path.display()))
}

fn mse_to_psnr(mse: f64) -> f64 {
    if mse <= 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

fn compute_channel_psnr(src: &[u8], dec: &[u8], format: TextureFormat) -> (f64, Option<f64>) {
    let n_px = (src.len() / 4).max(1) as f64;
    let color_channels = match format {
        TextureFormat::R11 | TextureFormat::SignedR11 => 1usize,
        TextureFormat::Rg11 | TextureFormat::SignedRg11 => 2usize,
        _ => 3usize,
    };

    let mut color_sse = 0.0f64;
    let mut alpha_sse = 0.0f64;
    for (s, d) in src.as_chunks::<4>().0.iter().zip(dec.as_chunks::<4>().0) {
        for ch in 0..color_channels {
            let diff = f64::from(s[ch]) - f64::from(d[ch]);
            color_sse += diff * diff;
        }
        if format.has_alpha() {
            let da = f64::from(s[3]) - f64::from(d[3]);
            alpha_sse += da * da;
        }
    }

    let color_psnr = mse_to_psnr(color_sse / (n_px * color_channels as f64));
    let alpha_psnr = format.has_alpha().then(|| mse_to_psnr(alpha_sse / n_px));
    (color_psnr, alpha_psnr)
}

fn print_stats(format: TextureFormat, dims: Dimensions, stats: EncodeStats) {
    if format.is_r11_family() {
        let _ = writeln!(
            io::stderr(),
            "etctool-rs: {format} {}x{} ({} blocks) | const_eac={}",
            dims.width(),
            dims.height(),
            stats.blocks_total,
            stats.constant_alpha_blocks
        );
    } else {
        let _ = writeln!(
            io::stderr(),
            "etctool-rs: {format} {}x{} ({} blocks) | planar={} diff={} indiv={} T={} H={} | solid_rgb={} const_alpha={}",
            dims.width(),
            dims.height(),
            stats.blocks_total,
            stats.planar_blocks,
            stats.differential_blocks,
            stats.individual_blocks,
            stats.t_blocks,
            stats.h_blocks,
            stats.solid_rgb_blocks,
            stats.constant_alpha_blocks
        );
    }
}

fn print_quality_stats(format: TextureFormat, src_rgba: &[u8], dec_rgba: &[u8]) {
    let (color_psnr, alpha_psnr) = compute_channel_psnr(src_rgba, dec_rgba, format);
    let label = match format {
        TextureFormat::R11 | TextureFormat::SignedR11 => "R",
        TextureFormat::Rg11 | TextureFormat::SignedRg11 => "RG",
        _ => "RGB",
    };
    if let Some(a_psnr) = alpha_psnr {
        let _ = writeln!(
            io::stderr(),
            "etctool-rs: PSNR {label}={color_psnr:.2} dB | Alpha={a_psnr:.2} dB"
        );
    } else {
        let _ = writeln!(io::stderr(), "etctool-rs: PSNR {label}={color_psnr:.2} dB");
    }
}

fn read_exact_raw_rgba<R: Read>(
    reader: &mut R,
    expected: usize,
    dims: Dimensions,
    source_desc: &str,
) -> Result<Vec<u8>, String> {
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(expected)
        .map_err(|e| format!("failed to allocate {expected}-byte raw input buffer: {e}"))?;

    reader
        .by_ref()
        .take(expected as u64)
        .read_to_end(&mut rgba)
        .map_err(|e| format!("failed to read {source_desc}: {e}"))?;

    if rgba.len() != expected {
        return Err(format!(
            "raw input length mismatch for {}x{} RGBA8: expected {expected} bytes, got {}",
            dims.width(),
            dims.height(),
            rgba.len()
        ));
    }

    let mut trailing = [0u8; 1];
    let extra = reader
        .read(&mut trailing)
        .map_err(|e| format!("failed to read {source_desc}: {e}"))?;
    if extra > 0 {
        return Err(format!(
            "raw input length mismatch for {}x{} RGBA8: expected {expected} bytes, got >{expected} (trailing bytes)",
            dims.width(),
            dims.height()
        ));
    }

    Ok(rgba)
}

fn run_raw(args: &RawArgs) -> Result<(), String> {
    let dims = Dimensions::new(args.width, args.height).map_err(|e| e.to_string())?;
    let expected = dims.rgba_byte_len();
    if expected > MAX_IMAGE_BYTES {
        return Err(format!(
            "raw image {}x{} ({expected} bytes) exceeds maximum allowed {MAX_IMAGE_BYTES} bytes",
            dims.width(),
            dims.height()
        ));
    }

    let use_stdin = args.input.as_ref().is_none_or(|p| p.as_os_str() == "-");
    let rgba = if use_stdin {
        let mut stdin = io::stdin().lock();
        read_exact_raw_rgba(&mut stdin, expected, dims, "raw RGBA8 from stdin")?
    } else if let Some(path) = &args.input {
        let mut f = File::open(path)
            .map_err(|e| format!("failed to open input '{}': {e}", path.display()))?;
        read_exact_raw_rgba(
            &mut f,
            expected,
            dims,
            &format!("input '{}'", path.display()),
        )?
    } else {
        return Err("missing raw input source".to_string());
    };

    let options = EncodeOptions::default()
        .with_effort(args.effort)
        .with_metric(args.metric)
        .with_jobs(args.jobs);

    let (blocks, stats) =
        encode_format(&rgba, dims, args.format, &options).map_err(|e| e.to_string())?;

    let use_stdout = args.output.as_ref().is_none_or(|p| p.as_os_str() == "-");
    if use_stdout {
        let mut stdout = io::stdout().lock();
        stdout
            .write_all(&blocks)
            .and_then(|()| stdout.flush())
            .map_err(|e| format!("failed to write raw ETC2 blocks to stdout: {e}"))?;
    } else if let Some(path) = &args.output {
        let mut f = File::create(path)
            .map_err(|e| format!("failed to create output '{}': {e}", path.display()))?;
        f.write_all(&blocks)
            .and_then(|()| f.flush())
            .map_err(|e| format!("failed to write output '{}': {e}", path.display()))?;
    }

    if args.verbose || args.stats {
        print_stats(args.format, dims, stats);
    }
    if args.stats {
        let decoded = decode_format_rgba8(&blocks, dims, args.format).map_err(|e| e.to_string())?;
        print_quality_stats(args.format, &rgba, &decoded);
    }
    Ok(())
}

fn run_decode(args: &DecodeArgs) -> Result<(), String> {
    let file = File::open(&args.input)
        .map_err(|e| format!("failed to open KTX '{}': {e}", args.input.display()))?;
    let mut ktx_bytes = Vec::new();
    file.take(MAX_KTX_BYTES.saturating_add(1))
        .read_to_end(&mut ktx_bytes)
        .map_err(|e| format!("failed to read KTX '{}': {e}", args.input.display()))?;
    if (ktx_bytes.len() as u64) > MAX_KTX_BYTES {
        return Err(format!(
            "KTX '{}': file size exceeds maximum allowed {MAX_KTX_BYTES} bytes",
            args.input.display()
        ));
    }

    let tex = read_ktx_v1(&ktx_bytes).map_err(|e| e.to_string())?;
    if tex.dims.rgba_byte_len() > MAX_IMAGE_BYTES {
        return Err(format!(
            "KTX '{}': decoded RGBA8 size {} bytes ({}x{}) exceeds maximum allowed {MAX_IMAGE_BYTES} bytes",
            args.input.display(),
            tex.dims.rgba_byte_len(),
            tex.dims.width(),
            tex.dims.height()
        ));
    }

    let rgba = decode_format_rgba8(&tex.blocks, tex.dims, tex.format).map_err(|e| e.to_string())?;
    write_rgba8_png(&args.output, &rgba, tex.dims)?;

    if args.stats {
        let mut stats = EncodeStats {
            blocks_total: tex.dims.block_count(),
            ..EncodeStats::default()
        };
        if !tex.format.is_r11_family() {
            let bpb = tex.format.block_byte_len();
            let rgb_off = if tex.format.has_eac_alpha() { 8 } else { 0 };
            for chunk in tex.blocks.chunks_exact(bpb) {
                let mut rgb8 = [0u8; 8];
                rgb8.copy_from_slice(&chunk[rgb_off..rgb_off + 8]);
                match classify_rgb_block_mode(&rgb8, tex.format) {
                    RgbMode::Individual => stats.individual_blocks += 1,
                    RgbMode::Differential => stats.differential_blocks += 1,
                    RgbMode::T => stats.t_blocks += 1,
                    RgbMode::H => stats.h_blocks += 1,
                    RgbMode::Planar => stats.planar_blocks += 1,
                }
            }
        }
        print_stats(tex.format, tex.dims, stats);
    }
    Ok(())
}

fn run_etctool_compat(cli: &RootCli) -> Result<(), String> {
    let input = cli
        .input
        .as_ref()
        .ok_or_else(|| "missing input PNG path (or use `etctool-rs raw --help`)".to_string())?;
    if cli.output.is_none() && cli.decode.is_none() {
        return Err(
            "missing output path (`-output <out.ktx>` / `--output <out.ktx>` or `-decode <out.png>`)"
                .to_string(),
        );
    }

    if cli.mipmaps != 1 {
        return Err(format!(
            "unsupported mipmap count {}: only single-mip (1) output is supported",
            cli.mipmaps
        ));
    }

    let (rgba, dims) = decode_png_to_rgba8(input)?;
    let options = EncodeOptions::default()
        .with_effort(cli.effort)
        .with_metric(cli.metric)
        .with_jobs(cli.jobs);

    let (blocks, stats) =
        encode_format(&rgba, dims, cli.format, &options).map_err(|e| e.to_string())?;

    if let Some(output) = &cli.output {
        let ktx = write_ktx_v1_format(cli.format, dims, &blocks).map_err(|e| e.to_string())?;
        let mut f = File::create(output)
            .map_err(|e| format!("failed to create KTX output '{}': {e}", output.display()))?;
        f.write_all(&ktx)
            .and_then(|()| f.flush())
            .map_err(|e| format!("failed to write KTX output '{}': {e}", output.display()))?;
    }

    let need_decode = cli.decode.is_some() || cli.stats;
    let decoded_opt = if need_decode {
        Some(decode_format_rgba8(&blocks, dims, cli.format).map_err(|e| e.to_string())?)
    } else {
        None
    };

    if let (Some(dec_path), Some(dec_rgba)) = (&cli.decode, &decoded_opt) {
        write_rgba8_png(dec_path, dec_rgba, dims)?;
    }

    if cli.verbose || cli.stats {
        print_stats(cli.format, dims, stats);
    }
    if cli.stats
        && let Some(dec_rgba) = &decoded_opt
    {
        print_quality_stats(cli.format, &rgba, dec_rgba);
    }
    Ok(())
}

/// Runs the CLI from an explicit argument iterator and returns a process [`ExitCode`].
pub fn run_from_args<I, S>(args: I) -> ExitCode
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let normalized = normalize_legacy_args(args);
    let parsed = match RootCli::try_parse_from(normalized) {
        Ok(cli) => cli,
        Err(err) => {
            let code = if err.use_stderr() {
                ExitCode::from(2)
            } else {
                ExitCode::SUCCESS
            };
            let _ = err.print();
            return code;
        }
    };

    let result = match &parsed.command {
        Some(Command::Raw(raw_args)) => run_raw(raw_args),
        Some(Command::Decode(decode_args)) => run_decode(decode_args),
        None => run_etctool_compat(&parsed),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            let _ = writeln!(io::stderr(), "error: {msg}");
            ExitCode::FAILURE
        }
    }
}
