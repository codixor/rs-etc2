//! KTX v1 container contract, malformed-input safety, and `etctool-rs` CLI tests.

use std::error::Error;
#[cfg(feature = "cli")]
use std::fs::{self, File};
#[cfg(feature = "cli")]
use std::io::Write;
#[cfg(feature = "cli")]
use std::path::PathBuf;
#[cfg(feature = "cli")]
use std::process::{Command, Stdio};
#[cfg(feature = "cli")]
use std::sync::atomic::{AtomicU64, Ordering};

use etc2_rs::{
    Dimensions, EncodeOptions, GL_COMPRESSED_RGBA8_ETC2_EAC, GL_RGBA, KTX1_MAGIC, KtxError,
    TextureFormat, encode_format, encode_rgba8, read_ktx_v1, write_ktx_v1, write_ktx_v1_format,
};

type TestResult = Result<(), Box<dyn Error>>;

#[cfg(feature = "cli")]
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "cli")]
fn unique_temp_dir(prefix: &str) -> Result<PathBuf, Box<dyn Error>> {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("etc2_rs_{prefix}_{pid}_{id}"));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

#[test]
fn ktx_v1_header_exact_layout_and_roundtrip() -> TestResult {
    let dims = Dimensions::new(13, 19)?;
    let rgba = vec![96u8; dims.rgba_byte_len()];
    let (blocks, _) = encode_rgba8(&rgba, dims, &EncodeOptions::default())?;
    let ktx = write_ktx_v1(dims, &blocks)?;

    assert_eq!(ktx.len(), 64 + 4 + blocks.len());
    assert_eq!(&ktx[0..12], &KTX1_MAGIC);
    assert_eq!(
        u32::from_le_bytes([ktx[12], ktx[13], ktx[14], ktx[15]]),
        0x0403_0201
    );
    assert_eq!(
        u32::from_le_bytes([ktx[28], ktx[29], ktx[30], ktx[31]]),
        GL_COMPRESSED_RGBA8_ETC2_EAC
    );
    assert_eq!(
        u32::from_le_bytes([ktx[32], ktx[33], ktx[34], ktx[35]]),
        GL_RGBA
    );
    assert_eq!(u32::from_le_bytes([ktx[36], ktx[37], ktx[38], ktx[39]]), 13);
    assert_eq!(u32::from_le_bytes([ktx[40], ktx[41], ktx[42], ktx[43]]), 19);
    assert_eq!(u32::from_le_bytes([ktx[60], ktx[61], ktx[62], ktx[63]]), 0);
    assert_eq!(
        u32::from_le_bytes([ktx[64], ktx[65], ktx[66], ktx[67]]) as usize,
        blocks.len()
    );

    let parsed = read_ktx_v1(&ktx)?;
    assert_eq!(parsed.format, TextureFormat::Rgba8);
    assert_eq!(parsed.dims, dims);
    assert_eq!(parsed.blocks, blocks);
    Ok(())
}

#[test]
fn ktx_v1_all_11_formats_roundtrip_and_base_format_validation() -> TestResult {
    let dims = Dimensions::new(13, 11)?;
    let mut rgba = vec![0u8; dims.rgba_byte_len()];
    for (i, b) in rgba.iter_mut().enumerate() {
        *b = ((i * 29 + 13) & 255) as u8;
    }

    for fmt in TextureFormat::ALL {
        let (blocks, _) = encode_format(&rgba, dims, fmt, &EncodeOptions::default())?;
        let ktx = write_ktx_v1_format(fmt, dims, &blocks)?;
        assert_eq!(
            u32::from_le_bytes([ktx[28], ktx[29], ktx[30], ktx[31]]),
            fmt.gl_internal_format()
        );
        assert_eq!(
            u32::from_le_bytes([ktx[32], ktx[33], ktx[34], ktx[35]]),
            fmt.gl_base_internal_format()
        );
        let parsed = read_ktx_v1(&ktx)?;
        assert_eq!(parsed.format, fmt);
        assert_eq!(parsed.dims, dims);
        assert_eq!(parsed.blocks, blocks);

        // Mutating glBaseInternalFormat to an incompatible value must fail cleanly.
        let mut bad_base = ktx.clone();
        bad_base[32..36].copy_from_slice(&0x1902u32.to_le_bytes()); // GL_DEPTH_COMPONENT
        assert!(matches!(
            read_ktx_v1(&bad_base),
            Err(KtxError::UnsupportedHeaderField {
                field: "glBaseInternalFormat",
                ..
            })
        ));
    }
    Ok(())
}

#[test]
fn ktx_v1_rejects_malformed_and_hostile_inputs_without_panicking() -> TestResult {
    assert!(matches!(read_ktx_v1(&[]), Err(KtxError::Truncated { .. })));
    assert!(matches!(
        read_ktx_v1(&[0u8; 68]),
        Err(KtxError::InvalidMagic)
    ));

    let dims = Dimensions::new(4, 4)?;
    let valid = write_ktx_v1(dims, &[0u8; 16])?;

    // Bad endianness
    let mut bad_endian = valid.clone();
    bad_endian[12..16].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    assert!(matches!(
        read_ktx_v1(&bad_endian),
        Err(KtxError::InvalidEndianness(0xDEAD_BEEF))
    ));

    // Wrong format (DXT1 / 0x83F0 is genuinely unsupported)
    let mut bad_fmt = valid.clone();
    bad_fmt[28..32].copy_from_slice(&0x83F0u32.to_le_bytes());
    assert!(matches!(
        read_ktx_v1(&bad_fmt),
        Err(KtxError::UnsupportedFormat {
            gl_internal_format: 0x83F0
        })
    ));

    // Huge kv_bytes (attempt OOB / overflow)
    let mut huge_kv = valid.clone();
    huge_kv[60..64].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(read_ktx_v1(&huge_kv).is_err());

    // Truncated payload
    let truncated = &valid[..valid.len() - 1];
    assert!(matches!(
        read_ktx_v1(truncated),
        Err(KtxError::Truncated { .. })
    ));

    // Zero dimensions
    let mut zero_w = valid.clone();
    zero_w[36..40].copy_from_slice(&0u32.to_le_bytes());
    assert!(matches!(
        read_ktx_v1(&zero_w),
        Err(KtxError::InvalidDimensions {
            width: 0,
            height: 4
        })
    ));

    // L-2: Header fields glType, glFormat, pixelDepth, numberOfArrayElements, numberOfFaces
    for &(offset, bad_val, field_name) in &[
        (16usize, 0x1401u32, "glType"),
        (24usize, 0x1908u32, "glFormat"),
        (44usize, 2u32, "pixelDepth"),
        (48usize, 2u32, "numberOfArrayElements"),
        (52usize, 6u32, "numberOfFaces"),
    ] {
        let mut mutated = valid.clone();
        mutated[offset..offset + 4].copy_from_slice(&bad_val.to_le_bytes());
        assert!(
            matches!(
                read_ktx_v1(&mutated),
                Err(KtxError::UnsupportedHeaderField { field, .. }) if field == field_name
            ),
            "expected UnsupportedHeaderField for {field_name}"
        );
    }
    Ok(())
}

#[cfg(feature = "cli")]
#[test]
fn cli_etctool_compat_and_raw_mode_match_library() -> TestResult {
    let bin = env!("CARGO_BIN_EXE_etctool-rs");
    let dir = unique_temp_dir("cli")?;
    let w = 13u32;
    let h = 11u32;
    let dims = Dimensions::new(w, h)?;

    let mut rgba = vec![0u8; dims.rgba_byte_len()];
    for y in 0..h {
        for x in 0..w {
            let off = ((y * w + x) * 4) as usize;
            rgba[off] = ((x * 19 + 10) & 255) as u8;
            rgba[off + 1] = ((y * 23 + 20) & 255) as u8;
            rgba[off + 2] = (((x + y) * 11) & 255) as u8;
            rgba[off + 3] = if x == 0 { 0 } else { 255 };
        }
    }

    // Write test RGBA PNG
    let png_path = dir.join("in.png");
    {
        let f = File::create(&png_path)?;
        let mut enc = png::Encoder::new(f, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header()?;
        writer.write_image_data(&rgba)?;
    }

    // 1. Run drop-in EtcTool compatibility mode (including float "-effort 40.0" like etc2.py!)
    let ktx_path = dir.join("out.ktx");
    let status = Command::new(bin)
        .arg(&png_path)
        .args([
            "-format", "RGBA8", "-effort", "40.0", "-jobs", "2", "-output",
        ])
        .arg(&ktx_path)
        .status()?;
    assert!(status.success(), "etctool-rs compat mode failed");

    let ktx_bytes = fs::read(&ktx_path)?;
    let parsed = read_ktx_v1(&ktx_bytes)?;
    assert_eq!(parsed.dims, dims);

    // 2. Run `raw` mode via stdin/stdout streaming
    let mut child = Command::new(bin)
        .args([
            "raw",
            "--width",
            "13",
            "--height",
            "11",
            "--effort",
            "40",
            "--jobs",
            "2",
            "--metric",
            "rec709-alpha",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&rgba)?;
    }
    let raw_out = child.wait_with_output()?;
    assert!(raw_out.status.success(), "etctool-rs raw mode failed");

    // 3. Compare with library direct encode_rgba8
    let (lib_blocks, _) = encode_rgba8(&rgba, dims, &EncodeOptions::default())?;
    assert_eq!(parsed.blocks, lib_blocks);
    assert_eq!(raw_out.stdout, lib_blocks);

    // 4. Also verify RGB8, Grayscale, GrayscaleAlpha, and Indexed+tRNS PNG normalization works cleanly
    let rgb_png = dir.join("rgb.png");
    {
        let f = File::create(&rgb_png)?;
        let mut enc = png::Encoder::new(f, 4, 4);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header()?;
        writer.write_image_data(&[120u8; 4 * 4 * 3])?;
    }
    let rgb_ktx = dir.join("rgb.ktx");
    let status_rgb = Command::new(bin)
        .arg(&rgb_png)
        .args(["-format", "RGBA8", "-effort", "20", "-output"])
        .arg(&rgb_ktx)
        .status()?;
    assert!(status_rgb.success());
    let parsed_rgb = read_ktx_v1(&fs::read(&rgb_ktx)?)?;
    assert_eq!(parsed_rgb.dims, Dimensions::new(4, 4)?);

    let gray_png = dir.join("gray.png");
    {
        let f = File::create(&gray_png)?;
        let mut enc = png::Encoder::new(f, 4, 4);
        enc.set_color(png::ColorType::Grayscale);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header()?;
        writer.write_image_data(&[200u8; 16])?;
    }
    let gray_ktx = dir.join("gray.ktx");
    let status_gray = Command::new(bin)
        .arg(&gray_png)
        .args(["-format", "RGBA8", "-effort", "20", "-output"])
        .arg(&gray_ktx)
        .status()?;
    assert!(status_gray.success());

    let ga_png = dir.join("ga.png");
    {
        let f = File::create(&ga_png)?;
        let mut enc = png::Encoder::new(f, 4, 4);
        enc.set_color(png::ColorType::GrayscaleAlpha);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header()?;
        writer.write_image_data(&[180u8, 128u8].repeat(16))?;
    }
    let ga_ktx = dir.join("ga.ktx");
    let status_ga = Command::new(bin)
        .arg(&ga_png)
        .args(["-format", "RGBA8", "-effort", "20", "-output"])
        .arg(&ga_ktx)
        .status()?;
    assert!(status_ga.success());

    let idx_png = dir.join("idx.png");
    {
        let f = File::create(&idx_png)?;
        let mut enc = png::Encoder::new(f, 4, 4);
        enc.set_color(png::ColorType::Indexed);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_palette(vec![255, 0, 0, 0, 255, 0]);
        enc.set_trns(vec![0, 255]);
        let mut writer = enc.write_header()?;
        writer.write_image_data(&[0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0])?;
    }
    let idx_ktx = dir.join("idx.ktx");
    let status_idx = Command::new(bin)
        .arg(&idx_png)
        .args(["-format", "RGBA8", "-effort", "20", "-output"])
        .arg(&idx_ktx)
        .status()?;
    assert!(status_idx.success());

    // 5. Genuinely unsupported format returns non-zero without panicking
    let bad_status = Command::new(bin)
        .arg(&rgb_png)
        .args(["-format", "BC7", "-output"])
        .arg(&rgb_ktx)
        .stderr(Stdio::null())
        .status()?;
    assert!(!bad_status.success());

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[cfg(feature = "cli")]
#[test]
fn cli_all_11_formats_all_6_metrics_decode_subcommand_stats_and_raw_format() -> TestResult {
    let bin = env!("CARGO_BIN_EXE_etctool-rs");
    let dir = unique_temp_dir("cli_all11")?;
    let w = 16u32;
    let h = 12u32;
    let dims = Dimensions::new(w, h)?;

    let mut rgba = vec![0u8; dims.rgba_byte_len()];
    for y in 0..h {
        for x in 0..w {
            let o = ((y * w + x) * 4) as usize;
            rgba[o] = ((x * 15 + 20) & 255) as u8;
            rgba[o + 1] = ((y * 19 + 30) & 255) as u8;
            rgba[o + 2] = (200 - (x + y) * 3) as u8;
            rgba[o + 3] = if x < 4 { 0 } else { 255 };
        }
    }

    let png_path = dir.join("src.png");
    {
        let f = File::create(&png_path)?;
        let mut enc = png::Encoder::new(f, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header()?;
        writer.write_image_data(&rgba)?;
    }

    // 1. All 11 formats via -format + -output + -decode + -stats + `decode` subcommand
    for fmt in TextureFormat::ALL {
        let name = fmt.canonical_name();
        let ktx_path = dir.join(format!("{name}.ktx"));
        let dec_inline_png = dir.join(format!("{name}_inline.png"));
        let dec_subcmd_png = dir.join(format!("{name}_subcmd.png"));

        let out = Command::new(bin)
            .arg(&png_path)
            .args(["-format", name, "-effort", "20", "-stats", "-output"])
            .arg(&ktx_path)
            .arg("-decode")
            .arg(&dec_inline_png)
            .output()?;
        assert!(
            out.status.success(),
            "CLI encode failed for {name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr_str = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr_str.contains("PSNR"),
            "expected PSNR in -stats stderr for {name}, got: {stderr_str}"
        );

        let parsed = read_ktx_v1(&fs::read(&ktx_path)?)?;
        assert_eq!(parsed.format, fmt);
        assert_eq!(parsed.dims, dims);

        // `decode <in.ktx> -o <out.png> --stats` subcommand
        let dec_out = Command::new(bin)
            .arg("decode")
            .arg(&ktx_path)
            .arg("-o")
            .arg(&dec_subcmd_png)
            .arg("--stats")
            .output()?;
        assert!(
            dec_out.status.success(),
            "CLI decode subcommand failed for {name}: {}",
            String::from_utf8_lossy(&dec_out.stderr)
        );

        let (inline_rgba, inline_dims) = etc2_rs::cli::decode_png_to_rgba8(&dec_inline_png)?;
        let (subcmd_rgba, subcmd_dims) = etc2_rs::cli::decode_png_to_rgba8(&dec_subcmd_png)?;
        assert_eq!(inline_dims, dims);
        assert_eq!(subcmd_dims, dims);
        assert_eq!(inline_rgba, subcmd_rgba);
    }

    // 2. All 6 -errormetric values
    for metric in [
        "rgba",
        "rgbx",
        "rec709",
        "rec709-alpha",
        "numeric",
        "normalxyz",
    ] {
        let ktx_path = dir.join(format!("metric_{metric}.ktx"));
        let status = Command::new(bin)
            .arg(&png_path)
            .args([
                "-format",
                "RGB8",
                "-errormetric",
                metric,
                "-effort",
                "10",
                "-output",
            ])
            .arg(&ktx_path)
            .stderr(Stdio::null())
            .status()?;
        assert!(status.success(), "CLI failed for -errormetric {metric}");
    }

    // 3. `raw --format <FMT>` matches encode_format bit-for-bit
    for fmt in [
        TextureFormat::Etc1,
        TextureFormat::Rgb8,
        TextureFormat::Rgb8A1,
        TextureFormat::R11,
        TextureFormat::SignedRg11,
    ] {
        let mut child = Command::new(bin)
            .args([
                "raw",
                "--width",
                "16",
                "--height",
                "12",
                "--format",
                fmt.canonical_name(),
                "--effort",
                "20",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&rgba)?;
        }
        let raw_out = child.wait_with_output()?;
        assert!(
            raw_out.status.success(),
            "raw --format {} failed: {}",
            fmt,
            String::from_utf8_lossy(&raw_out.stderr)
        );
        let (expected, _) = encode_format(
            &rgba,
            dims,
            fmt,
            &EncodeOptions::default().with_effort(etc2_rs::Effort::clamped(20)),
        )?;
        assert_eq!(raw_out.stdout, expected);
    }

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[cfg(feature = "cli")]
fn png_crc32(chunk_type: [u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

#[cfg(feature = "cli")]
fn crafted_huge_ihdr_png(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]); // PNG signature
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // RGBA
    let crc = png_crc32(*b"IHDR", &ihdr);
    out.extend_from_slice(&13u32.to_be_bytes());
    out.extend_from_slice(b"IHDR");
    out.extend_from_slice(&ihdr);
    out.extend_from_slice(&crc.to_be_bytes());
    // Minimal IDAT chunk so `png::Decoder::read_info()` completes and returns the huge IHDR dimensions
    // before our `MAX_IMAGE_BYTES` guard rejects allocation.
    let idat = [0x78u8, 0x9C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01];
    let idat_crc = png_crc32(*b"IDAT", &idat);
    out.extend_from_slice(&(idat.len() as u32).to_be_bytes());
    out.extend_from_slice(b"IDAT");
    out.extend_from_slice(&idat);
    out.extend_from_slice(&idat_crc.to_be_bytes());
    let iend_crc = png_crc32(*b"IEND", &[]);
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(b"IEND");
    out.extend_from_slice(&iend_crc.to_be_bytes());
    out
}

#[cfg(feature = "cli")]
#[test]
fn cli_rejects_huge_ihdr_png_huge_raw_oversized_stdin_and_excessive_jobs() -> TestResult {
    let bin = env!("CARGO_BIN_EXE_etctool-rs");
    let dir = unique_temp_dir("sec")?;

    // H-1: Crafted 100000x100000 PNG header (~40 GiB RGBA8) rejected without OOM.
    let bomb_png = dir.join("bomb.png");
    fs::write(&bomb_png, crafted_huge_ihdr_png(100_000, 100_000))?;
    let err = etc2_rs::cli::decode_png_to_rgba8(&bomb_png);
    assert!(
        matches!(err, Err(ref msg) if msg.contains("exceeds maximum allowed")),
        "expected MAX_IMAGE_BYTES rejection, got {err:?}"
    );
    let bomb_ktx = dir.join("bomb.ktx");
    let bomb_status = Command::new(bin)
        .arg(&bomb_png)
        .args(["-format", "RGBA8", "-output"])
        .arg(&bomb_ktx)
        .stderr(Stdio::null())
        .status()?;
    assert!(!bomb_status.success());

    // H-2a: Raw mode huge --width/--height (~3.6 GiB) rejected before allocation.
    let huge_raw = Command::new(bin)
        .args(["raw", "--width", "30000", "--height", "30000"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()?;
    assert!(!huge_raw.status.success());
    let huge_err = String::from_utf8_lossy(&huge_raw.stderr);
    assert!(
        huge_err.contains("exceeds maximum allowed"),
        "unexpected stderr: {huge_err}"
    );

    // H-2b: Raw mode oversized stdin rejected cleanly via .take(expected + 1).
    let mut child = Command::new(bin)
        .args(["raw", "--width", "4", "--height", "4"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        // 4x4 RGBA8 expects 64 bytes; send 1024 bytes (ignore BrokenPipe if child exits early).
        let _ = stdin.write_all(&[0u8; 1024]);
    }
    let over_out = child.wait_with_output()?;
    assert!(!over_out.status.success());
    let over_err = String::from_utf8_lossy(&over_out.stderr);
    assert!(
        over_err.contains("trailing bytes"),
        "expected trailing bytes rejection, got: {over_err}"
    );

    // L-1: Excessive --jobs rejected cleanly.
    let bad_jobs = Command::new(bin)
        .args(["raw", "--width", "4", "--height", "4", "--jobs", "5000"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()?;
    assert!(!bad_jobs.status.success());

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[cfg(feature = "cli")]
#[test]
fn normalize_legacy_args_handles_equals_and_flag_like_values() {
    use etc2_rs::cli::normalize_legacy_args;

    let norm = |args: &[&str]| -> Vec<String> {
        normalize_legacy_args(args)
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect()
    };

    // -output=foo.ktx and -errormetric=rgb rewrite cleanly.
    assert_eq!(
        norm(&[
            "etctool-rs",
            "in.png",
            "-format=RGBA8",
            "-effort=40.0",
            "-errormetric=rgb",
            "-output=foo.ktx",
        ]),
        vec![
            "etctool-rs",
            "in.png",
            "--format=RGBA8",
            "--effort=40.0",
            "--metric=rgb",
            "--output=foo.ktx",
        ]
    );

    // Flag-like value after value-taking flag (-output -verbose, -decode -stats) MUST pass through untouched!
    assert_eq!(
        norm(&[
            "etctool-rs",
            "in.png",
            "-output",
            "-verbose",
            "-decode",
            "-stats",
            "-stats",
            "-verbose"
        ]),
        vec![
            "etctool-rs",
            "in.png",
            "--output",
            "-verbose",
            "--decode",
            "-stats",
            "--stats",
            "--verbose"
        ]
    );

    // Short -o and long --output also protect following value token.
    assert_eq!(
        norm(&["etctool-rs", "in.png", "-o", "-format", "--output", "-jobs"]),
        vec!["etctool-rs", "in.png", "-o", "-format", "--output", "-jobs"]
    );

    // After `--`, nothing is rewritten.
    assert_eq!(
        norm(&["etctool-rs", "--", "-output", "-verbose"]),
        vec!["etctool-rs", "--", "-output", "-verbose"]
    );
}
