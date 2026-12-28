# rs-etc2 (`etc2_rs` / `etctool-rs`)

A pure-Rust (`#![forbid(unsafe_code)]`), spec-exact **OpenGL ES 3.0 ETC1 / ETC2 / EAC** texture encoder, decoder, Khronos **KTX v1** container reader/writer, and drop-in **`EtcTool`-compatible CLI** supporting all **11 OpenGL ES 3.0 texture formats** and **`NormalXyz`** tangent-space normal compression.

[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![Rust](https://img.shields.io/badge/rust-edition%202024%20%7C%20forbid(unsafe__code)-orange.svg)](#installation)

---

## Features

- **100% Safe Rust (`#![forbid(unsafe_code)]`)**: Zero C/C++ dependencies, zero `unsafe`, `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]`, and checked arithmetic in release builds.
- **All 11 OpenGL ES 3.0 Appendix C Formats**:
  - **5-Mode ETC2 RGB** (`Individual`, `Differential`, `T`, `H`, `Planar`) for `RGB8`, `SRGB8`, `RGBA8`, `SRGBA8`
  - **ETC1 Legacy** (`Individual` + `Differential` only) for `ETC1`
  - **1-Bit Punch-Through Alpha** (`RGB8A1`, `SRGB8A1`) with spec-exact `opaque` bit handling across Differential, T, H, and Planar modes
  - **11-Bit Unsigned & Signed EAC** (`R11`, `SIGNED_R11`, `RG11`, `SIGNED_RG11`) with full 11-bit (`f32`) encode/decode APIs and exact constant-block encoding
- **4 Perceptual & Geometric Error Metrics** (`ErrorMetric::{Rec709Alpha, Rgba, Rgb, NormalXyz}` — plus `EtcTool` CLI aliases `rec709-alpha`, `rec709`, `rgba`, `rgb`, `rgbx`, `numeric`, `normalxyz`):
  - Perceptual Rec.709 alpha-weighted (`Rec709Alpha`, default), uniform RGBA/RGB, and **`NormalXyz`** (unit-sphere cosine error for normal maps in `RGB8`, `RG11`, and `SIGNED_RG11`)
- **Lock-Free Batched Rayon Parallelism**:
  - 16-block task batching with zero mutexes and `jobs = 0` active-pool inheritance (never spawns nested thread pools)
  - **100% bit-exact deterministic output** across `-j 1`, `-j 2`, `-j 4`, and `-j 0`
- **Khronos KTX v1 Container + Drop-In `EtcTool` CLI**:
  - Full KTX v1 writer & reader across all 11 GL internal formats
  - Supports both modern flags (`--format`, `--effort`, `--metric`, `--jobs`, `--decode`, `--stats`) and legacy single-dash `EtcTool` flags (`-format`, `-effort`, `-errormetric`, `-jobs`, `-output`, `-decode`, `-stats`)
  - Includes `decode` (KTX v1 → RGBA8 PNG) and `raw` (zero-overhead raw RGBA8 streaming) subcommands
- **Minimal Dependency Footprint**:
  - Core library (`--no-default-features`) depends **only on `thiserror`**.

---

## Supported Formats (All 11 OpenGL ES 3.0 Formats)

| Format | OpenGL ES 3.0 Internal Format | Bytes / 4×4 Block | Bits / Pixel | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `ETC1` | `GL_ETC1_RGB8_OES` (`0x8D64`) | 8 | 4 bpp | Legacy ETC1 (`Individual` + `Differential` only) |
| `RGB8` | `GL_COMPRESSED_RGB8_ETC2` (`0x9274`) | 8 | 4 bpp | Full 5-mode ETC2 RGB (`NormalXyz` supported) |
| `SRGB8` | `GL_COMPRESSED_SRGB8_ETC2` (`0x9275`) | 8 | 4 bpp | sRGB transfer-aware error weighting |
| `RGBA8` | `GL_COMPRESSED_RGBA8_ETC2_EAC` (`0x9278`) | 16 | 8 bpp | 5-mode ETC2 RGB + 8-bit EAC Alpha |
| `SRGBA8` | `GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC` (`0x9279`) | 16 | 8 bpp | sRGB RGB + linear EAC Alpha |
| `RGB8A1` | `GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2` (`0x9276`) | 8 | 4 bpp | 1-bit punch-through alpha (`a < 128 → (0,0,0,0)`) |
| `SRGB8A1` | `GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2` (`0x9277`) | 8 | 4 bpp | sRGB 1-bit punch-through alpha |
| `R11` | `GL_COMPRESSED_R11_EAC` (`0x9270`) | 8 | 4 bpp | Unsigned 11-bit single-channel (`[0.0, 1.0]`) |
| `SIGNED_R11` | `GL_COMPRESSED_SIGNED_R11_EAC` (`0x9271`) | 8 | 4 bpp | Signed 11-bit single-channel (`[-1.0, 1.0]`, never emits `-128`) |
| `RG11` | `GL_COMPRESSED_RG11_EAC` (`0x9272`) | 16 | 8 bpp | Unsigned 11-bit 2-channel (`NormalXyz` reconstructs `z`) |
| `SIGNED_RG11` | `GL_COMPRESSED_SIGNED_RG11_EAC` (`0x9273`) | 16 | 8 bpp | Signed 11-bit 2-channel (`NormalXyz` reconstructs `z`) |

---

## Quality & Performance Highlights

Measured on an Apple Silicon host (`Effort::DEFAULT = 40`):

- **Tangent-Space Normal Sphere Angular Error**:
  - `RGB8` (`Numeric`): `0.8911°` → `RGB8` (`NormalXyz`): **`0.2646°`** *(3.37× lower angular error)*
  - `RG11` (`NormalXyz`): **`0.1419°`**
  - `SIGNED_RG11` (`NormalXyz`): **`0.1151°`**
- **11-Bit Constant Accuracy**: Exact `0` error across all 2,048 unsigned `R11` and 2,047 signed `SIGNED_R11` constant levels.
- **`1024×1024` `RGBA8` End-to-End CLI Throughput (`effort=40`, including PNG decode + KTX write)**:
  - `-j 1`: `388.9 ms`
  - `-j 2`: `205.8 ms`
  - `-j 4`: `126.8 ms`
  - `-j 0` (auto): **`64.8 ms`** (**`6.00×`** speedup, identical SHA-256 across all thread counts)

---

## Installation

### As a Library

Add to your `Cargo.toml`:

```toml
[dependencies]
etc2_rs = { git = "https://github.com/codixor/rs-etc2" }
```

For minimal builds (zero Rayon, zero PNG/CLI — `thiserror` only):

```toml
[dependencies]
etc2_rs = { git = "https://github.com/codixor/rs-etc2", default-features = false }
```

### Cargo Features

| Feature | Default | Description |
| :--- | :---: | :--- |
| `parallel` | Yes | Lock-free batched Rayon parallel block encoding (`jobs != 1`) |
| `png` | Via `cli` | PNG decode/encode support normalized to RGBA8 |
| `cli` | Yes | Builds the `etctool-rs` binary (`png` + `clap`) |
| `async-tokio` | No | Opt-in non-blocking Tokio async bridge (`AsyncEncoder` + `*_async` helpers) |

### As a CLI Binary (`etctool-rs`)

```bash
cargo install --git https://github.com/codixor/rs-etc2 --bin etctool-rs
```

---

## Library Usage

### Encode & Decode `ETC2_RGBA8_EAC`

```rust
use etc2_rs::{Dimensions, EncodeOptions, decode_rgba8, encode_rgba8};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dims = Dimensions::new(64, 64)?;
    let rgba = vec![128u8; dims.rgba_byte_len()];

    let (blocks, stats) = encode_rgba8(&rgba, dims, &EncodeOptions::default())?;
    println!(
        "Encoded {} blocks (planar={})",
        stats.blocks_total, stats.planar_blocks
    );

    let decoded = decode_rgba8(&blocks, dims)?;
    assert_eq!(decoded.len(), rgba.len());
    Ok(())
}
```

### Encode Normal Maps with `NormalXyz` (`RGB8`, `RG11`, `SIGNED_RG11`) & KTX v1

```rust
use etc2_rs::{
    Dimensions, Effort, EncodeOptions, ErrorMetric, TextureFormat,
    encode_format, read_ktx_v1, write_ktx_v1_format,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dims = Dimensions::new(64, 64)?;
    let rgba = vec![128u8; dims.rgba_byte_len()];

    let opts = EncodeOptions::default()
        .with_effort(Effort::DEFAULT)
        .with_metric(ErrorMetric::NormalXyz);

    let (blocks, _stats) = encode_format(&rgba, dims, TextureFormat::SignedRg11, &opts)?;
    let ktx_bytes = write_ktx_v1_format(TextureFormat::SignedRg11, dims, &blocks)?;

    let parsed = read_ktx_v1(&ktx_bytes)?;
    assert_eq!(parsed.format, TextureFormat::SignedRg11);
    Ok(())
}
```

### High-Precision 11-Bit `f32` EAC (`R11` / `SIGNED_R11` / `RG11` / `SIGNED_RG11`)

Use `encode_r11_f32` / `decode_r11_f32` (`[0.0, 1.0]` unsigned or `[-1.0, 1.0]` signed) and `encode_rg11_f32` / `decode_rg11_f32` (interleaved `[r, g]` pairs) directly without 8-bit quantization loss.

### Async Tokio Bridge (`async-tokio`)

Enable the opt-in `async-tokio` feature to offload encoding and decoding off Tokio's async reactor (via Rayon + `tokio::sync::oneshot` when `parallel` is enabled, or `tokio::task::spawn_blocking` otherwise), with cooperative cancellation and panic containment:

```rust
use etc2_rs::{AsyncEncoder, Dimensions, EncodeOptions, TextureFormat, encode_format_async};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dims = Dimensions::new(64, 64)?;
    let rgba = vec![128u8; dims.rgba_byte_len()];

    // Top-level helpers dispatch onto Rayon's global pool (or spawn_blocking if !parallel)
    let (blocks, stats) =
        encode_format_async(rgba, dims, TextureFormat::Rgba8, EncodeOptions::default()).await?;
    assert_eq!(stats.blocks_total, dims.block_count());

    // Or reuse an AsyncEncoder handle (global or AsyncEncoder::with_threads(N) isolated pool)
    let encoder = AsyncEncoder::global();
    let decoded = encoder.decode_rgba8(blocks, dims).await?;
    assert_eq!(decoded.len(), dims.rgba_byte_len());
    Ok(())
}
```

---

## CLI Usage (`etctool-rs`)

### Encode PNG → KTX v1 (Modern Flags)

```bash
# Default RGBA8 with perceptual Rec.709 alpha-weighted metric
etctool-rs input.png --format RGBA8 --effort 40 --metric rec709-alpha -o output.ktx --stats

# Tangent-space normal map in SIGNED_RG11 with NormalXyz cosine metric
etctool-rs normal.png --format SIGNED_RG11 --effort 40 --metric normalxyz -o normal.ktx --stats

# Punch-through alpha (4 bpp) + decoded PNG preview
etctool-rs foliage.png --format SRGB8A1 --effort 60 -o foliage.ktx --decode preview.png
```

### Drop-In `EtcTool` Legacy Flags

```bash
etctool-rs input.png -format RGB8 -effort 40 -errormetric normalxyz -jobs 4 -output output.ktx -stats
```

### Decode KTX v1 → RGBA8 PNG

```bash
etctool-rs decode output.ktx -o decoded.png
```

### Raw RGBA8 Streaming (`raw`)

```bash
etctool-rs raw --width 512 --height 512 --format RGBA8 --effort 40 --metric rec709-alpha \
  -i input.rgba -o output.etc2
```

---

## Development & Verification

```bash
cargo fmt --all --check
cargo clippy --all-targets --all-features -- -D warnings
cargo clippy --no-default-features -- -D warnings
cargo test --all-features
cargo test --no-default-features
cargo test --doc --all-features
cargo deny check
cargo bench --bench encode_bench
```

---

## License

Dual-licensed under either of:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
