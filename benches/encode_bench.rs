//! Divan micro-benchmarks with allocation profiling for `etc2_rs` block, image, and decode paths.

use divan::counter::BytesCount;
use etc2_rs::{
    Block4x4, Dimensions, Effort, EncodeOptions, ErrorMetric, TextureFormat, decode_rgba8,
    encode_block, encode_format_into, encode_r11_f32_into, encode_rg11_f32_into, encode_rgba8,
    encode_rgba8_into,
};

#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

fn main() {
    divan::main();
}

fn make_gradient_rgba(w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let off = ((y * w + x) * 4) as usize;
            out[off] = ((x * 3 + y) & 255) as u8;
            out[off + 1] = ((x + y * 5) & 255) as u8;
            out[off + 2] = (((x ^ y) * 7) & 255) as u8;
            out[off + 3] = if (x + y) % 16 == 0 { 128 } else { 255 };
        }
    }
    out
}

#[divan::bench]
fn bench_block_solid(bencher: divan::Bencher) {
    let blk = Block4x4 {
        r: [120; 16],
        g: [155; 16],
        b: [180; 16],
        a: [255; 16],
    };
    let opts = EncodeOptions::default();
    bencher
        .counter(BytesCount::new(64usize))
        .bench(|| encode_block(divan::black_box(&blk), divan::black_box(&opts)));
}

#[divan::bench]
fn bench_block_planar_gradient(bencher: divan::Bencher) {
    let mut px = [[0u8; 4]; 16];
    for y in 0..4 {
        for x in 0..4 {
            px[y * 4 + x] = [
                (40 + x * 42 + y * 10) as u8,
                (30 + x * 18 + y * 44) as u8,
                (210 - x * 28 - y * 16) as u8,
                255,
            ];
        }
    }
    let blk = Block4x4::from_row_major_rgba(&px);
    let opts = EncodeOptions::default().with_effort(Effort::DEFAULT);
    bencher
        .counter(BytesCount::new(64usize))
        .bench(|| encode_block(divan::black_box(&blk), divan::black_box(&opts)));
}

#[divan::bench]
fn bench_block_sharp_cutout(bencher: divan::Bencher) {
    let mut px = [[0u8; 4]; 16];
    for (i, pixel) in px.iter_mut().enumerate() {
        *pixel = match ((i % 4) + (i / 4)).cmp(&3) {
            std::cmp::Ordering::Less => [0, 0, 0, 0],
            std::cmp::Ordering::Equal => [180, 120, 90, 128],
            std::cmp::Ordering::Greater => [225, 195, 175, 255],
        };
    }
    let blk = Block4x4::from_row_major_rgba(&px);
    let opts = EncodeOptions::default().with_effort(Effort::DEFAULT);
    bencher
        .counter(BytesCount::new(64usize))
        .bench(|| encode_block(divan::black_box(&blk), divan::black_box(&opts)));
}

#[divan::bench]
fn bench_block_complex_effort40(bencher: divan::Bencher) {
    let mut px = [[0u8; 4]; 16];
    for (i, pixel) in px.iter_mut().enumerate() {
        *pixel = [
            ((i * 19 + 20) & 255) as u8,
            ((i * 37 + 40) & 255) as u8,
            ((240 - i * 13) & 255) as u8,
            if i < 6 {
                0
            } else if i < 10 {
                (i * 25) as u8
            } else {
                255
            },
        ];
    }
    let blk = Block4x4::from_row_major_rgba(&px);
    let opts = EncodeOptions::default().with_effort(Effort::DEFAULT);
    bencher
        .counter(BytesCount::new(64usize))
        .bench(|| encode_block(divan::black_box(&blk), divan::black_box(&opts)));
}

#[divan::bench]
fn bench_small_mip_16x16_effort40(bencher: divan::Bencher) {
    let Ok(dims) = Dimensions::new(16, 16) else {
        return;
    };
    let rgba = make_gradient_rgba(16, 16);
    let mut out = vec![0u8; dims.encoded_byte_len()];
    let opts = EncodeOptions::default().with_effort(Effort::DEFAULT);
    bencher
        .counter(BytesCount::of_slice(&rgba))
        .bench_local(|| encode_rgba8_into(divan::black_box(&rgba), dims, &opts, &mut out));
}

#[divan::bench(args = [10u8, 40u8, 70u8])]
fn bench_image_256x256(bencher: divan::Bencher, effort: u8) {
    let Ok(dims) = Dimensions::new(256, 256) else {
        return;
    };
    let rgba = make_gradient_rgba(256, 256);
    let opts = EncodeOptions::default().with_effort(Effort::clamped(effort));
    bencher
        .counter(BytesCount::of_slice(&rgba))
        .bench(|| encode_rgba8(divan::black_box(&rgba), dims, &opts));
}

#[divan::bench(args = [0usize, 1usize])]
fn bench_image_256x256_into_jobs(bencher: divan::Bencher, jobs: usize) {
    let Ok(dims) = Dimensions::new(256, 256) else {
        return;
    };
    let rgba = make_gradient_rgba(256, 256);
    let mut out = vec![0u8; dims.encoded_byte_len()];
    let opts = EncodeOptions::default()
        .with_effort(Effort::DEFAULT)
        .with_jobs(jobs);
    bencher
        .counter(BytesCount::of_slice(&rgba))
        .bench_local(|| encode_rgba8_into(divan::black_box(&rgba), dims, &opts, &mut out));
}

#[divan::bench]
fn bench_decode_256x256(bencher: divan::Bencher) {
    let Ok(dims) = Dimensions::new(256, 256) else {
        return;
    };
    let rgba = make_gradient_rgba(256, 256);
    let Ok((blocks, _)) = encode_rgba8(&rgba, dims, &EncodeOptions::default()) else {
        return;
    };
    bencher
        .counter(BytesCount::of_slice(&rgba))
        .bench(|| decode_rgba8(divan::black_box(&blocks), dims));
}

fn make_hemisphere_normal_data(w: u32, h: u32) -> (Vec<u8>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = (w * h) as usize;
    let mut rgba = Vec::with_capacity(n * 4);
    let mut r11 = Vec::with_capacity(n);
    let mut rg11_u = Vec::with_capacity(n * 2);
    let mut rg11_s = Vec::with_capacity(n * 2);
    let cx = f64::from(w) * 0.5;
    let cy = f64::from(h) * 0.5;
    let radius = f64::from(w.min(h)) * 0.42;

    for y in 0..h {
        for x in 0..w {
            let dx = (f64::from(x) + 0.5 - cx) / radius;
            let dy = (f64::from(y) + 0.5 - cy) / radius;
            let r2 = dx * dx + dy * dy;
            let (nx, ny, nz) = if r2 <= 0.85 * 0.85 {
                (dx, dy, (1.0f64 - r2).sqrt())
            } else {
                (0.0, 0.0, 1.0)
            };
            let ux = (nx * 0.5 + 0.5) as f32;
            let uy = (ny * 0.5 + 0.5) as f32;
            let uz = (nz * 0.5 + 0.5) as f32;
            rgba.push((ux * 255.0).round().clamp(0.0, 255.0) as u8);
            rgba.push((uy * 255.0).round().clamp(0.0, 255.0) as u8);
            rgba.push((uz * 255.0).round().clamp(0.0, 255.0) as u8);
            rgba.push(255);
            r11.push(ux);
            rg11_u.push(ux);
            rg11_u.push(uy);
            rg11_s.push(nx as f32);
            rg11_s.push(ny as f32);
        }
    }
    (rgba, r11, rg11_u, rg11_s)
}

#[divan::bench(args = [
    TextureFormat::Etc1,
    TextureFormat::Rgb8,
    TextureFormat::Srgb8,
    TextureFormat::Rgba8,
    TextureFormat::Srgba8,
    TextureFormat::Rgb8A1,
    TextureFormat::Srgb8A1,
    TextureFormat::R11,
    TextureFormat::SignedR11,
    TextureFormat::Rg11,
    TextureFormat::SignedRg11,
])]
fn bench_format_128x128_effort40(bencher: divan::Bencher, format: TextureFormat) {
    let Ok(dims) = Dimensions::new(128, 128) else {
        return;
    };
    let rgba = make_gradient_rgba(128, 128);
    let mut out = vec![0u8; dims.encoded_byte_len_for(format)];
    let opts = EncodeOptions::default().with_effort(Effort::DEFAULT);
    bencher
        .counter(BytesCount::of_slice(&rgba))
        .bench_local(|| encode_format_into(divan::black_box(&rgba), dims, format, &opts, &mut out));
}

#[divan::bench]
fn bench_normalxyz_rgb8_128x128(bencher: divan::Bencher) {
    let Ok(dims) = Dimensions::new(128, 128) else {
        return;
    };
    let (rgba, _, _, _) = make_hemisphere_normal_data(128, 128);
    let mut out = vec![0u8; dims.encoded_byte_len_for(TextureFormat::Rgb8)];
    let opts = EncodeOptions::default()
        .with_effort(Effort::DEFAULT)
        .with_metric(ErrorMetric::NormalXyz);
    bencher
        .counter(BytesCount::of_slice(&rgba))
        .bench_local(|| {
            encode_format_into(
                divan::black_box(&rgba),
                dims,
                TextureFormat::Rgb8,
                &opts,
                &mut out,
            )
        });
}

#[divan::bench]
fn bench_normalxyz_rg11_128x128(bencher: divan::Bencher) {
    let Ok(dims) = Dimensions::new(128, 128) else {
        return;
    };
    let (_, _, rg11_u, _) = make_hemisphere_normal_data(128, 128);
    let mut out = vec![0u8; dims.encoded_byte_len_for(TextureFormat::Rg11)];
    let opts = EncodeOptions::default()
        .with_effort(Effort::DEFAULT)
        .with_metric(ErrorMetric::NormalXyz);
    bencher
        .counter(BytesCount::of_slice(&rg11_u))
        .bench_local(|| {
            encode_rg11_f32_into(
                divan::black_box(&rg11_u),
                dims,
                TextureFormat::Rg11,
                &opts,
                &mut out,
            )
        });
}

#[divan::bench]
fn bench_normalxyz_signed_rg11_128x128(bencher: divan::Bencher) {
    let Ok(dims) = Dimensions::new(128, 128) else {
        return;
    };
    let (_, _, _, rg11_s) = make_hemisphere_normal_data(128, 128);
    let mut out = vec![0u8; dims.encoded_byte_len_for(TextureFormat::SignedRg11)];
    let opts = EncodeOptions::default()
        .with_effort(Effort::DEFAULT)
        .with_metric(ErrorMetric::NormalXyz);
    bencher
        .counter(BytesCount::of_slice(&rg11_s))
        .bench_local(|| {
            encode_rg11_f32_into(
                divan::black_box(&rg11_s),
                dims,
                TextureFormat::SignedRg11,
                &opts,
                &mut out,
            )
        });
}

#[divan::bench(args = [TextureFormat::R11, TextureFormat::SignedR11])]
fn bench_r11_f32_into_128x128(bencher: divan::Bencher, format: TextureFormat) {
    let Ok(dims) = Dimensions::new(128, 128) else {
        return;
    };
    let (_, r11_u, _, _) = make_hemisphere_normal_data(128, 128);
    let samples: Vec<f32> = if format.is_signed() {
        r11_u.iter().map(|&v| v * 2.0 - 1.0).collect()
    } else {
        r11_u
    };
    let mut out = vec![0u8; dims.encoded_byte_len_for(format)];
    let opts = EncodeOptions::default().with_effort(Effort::DEFAULT);
    bencher
        .counter(BytesCount::of_slice(&samples))
        .bench_local(|| {
            encode_r11_f32_into(divan::black_box(&samples), dims, format, &opts, &mut out)
        });
}

#[divan::bench(args = [TextureFormat::Rg11, TextureFormat::SignedRg11])]
fn bench_rg11_f32_into_128x128(bencher: divan::Bencher, format: TextureFormat) {
    let Ok(dims) = Dimensions::new(128, 128) else {
        return;
    };
    let (_, _, rg11_u, rg11_s) = make_hemisphere_normal_data(128, 128);
    let samples = if format.is_signed() { rg11_s } else { rg11_u };
    let mut out = vec![0u8; dims.encoded_byte_len_for(format)];
    let opts = EncodeOptions::default().with_effort(Effort::DEFAULT);
    bencher
        .counter(BytesCount::of_slice(&samples))
        .bench_local(|| {
            encode_rg11_f32_into(divan::black_box(&samples), dims, format, &opts, &mut out)
        });
}
