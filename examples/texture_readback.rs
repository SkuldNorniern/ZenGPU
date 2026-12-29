//! Tile readback: one `copy_texture_region_to_buffer` and wait per tile, against one
//! `read_textures`. Prints medians in ms. Run with `--release`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::error::Error;
use std::time::{Duration, Instant};

use zengpu::hal::{
    AdapterRequest, BufferDesc, BufferUsage, DeviceRequest, Format, GpuDevice, GpuInstance,
    MemoryUsage, TexDim, TextureDesc, TextureHandle, TextureRead, TextureRegion, TextureUsage,
    TextureWrite,
};
use zengpu::vulkan::VulkanInstance;

const SIDE: u32 = 256;
const RUNS: usize = 25;

/// Milliseconds spent issuing, waiting and copying out.
type Phases = [f64; 3];

fn ms(from: Instant, to: Instant) -> f64 {
    to.duration_since(from).as_secs_f64() * 1e3
}

fn one_by_one(
    dev: &dyn GpuDevice,
    tiles: &[TextureHandle],
    row: u32,
    out: &mut [u8],
) -> Result<Phases, Box<dyn Error>> {
    let size = (row * SIDE) as usize;
    let buffer = dev.create_buffer(BufferDesc {
        size: size as u64,
        usage: BufferUsage::READBACK | BufferUsage::TRANSFER_DST,
        memory: MemoryUsage::Readback,
    })?;
    let mut spent = [0.0; 3];
    for (&tile, out) in tiles.iter().zip(out.chunks_mut(size)) {
        let start = Instant::now();
        let region = TextureRegion::rect(0, 0, SIDE, SIDE);
        let copy = dev.copy_texture_region_to_buffer(tile, region, buffer, 0, row)?;
        let issued = Instant::now();
        copy.wait(Duration::MAX)?;
        let done = Instant::now();
        dev.read_buffer_into(buffer, 0, out)?;
        spent[0] += ms(start, issued);
        spent[1] += ms(issued, done);
        spent[2] += ms(done, Instant::now());
    }
    dev.destroy_buffer(buffer);
    Ok(spent)
}

fn batched(
    dev: &dyn GpuDevice,
    tiles: &[TextureHandle],
    row: u32,
    out: &mut [u8],
) -> Result<Phases, Box<dyn Error>> {
    let size = (row * SIDE) as usize;
    let start = Instant::now();
    let reads: Vec<_> = tiles
        .iter()
        .map(|&tile| TextureRead::new(tile, TextureRegion::rect(0, 0, SIDE, SIDE)))
        .collect();
    let pixels = dev.read_textures(&reads)?;
    let issued = Instant::now();
    pixels.wait(Duration::MAX)?;
    let done = Instant::now();
    for (index, out) in out.chunks_mut(size).enumerate() {
        pixels.read_into(index, out)?;
    }
    Ok([
        ms(start, issued),
        ms(issued, done),
        ms(done, Instant::now()),
    ])
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn report(label: &str, runs: &[Phases]) {
    let of = |pick: fn(&Phases) -> f64| median(runs.iter().map(pick).collect());
    println!(
        "{label:<11} total {:8.2}  issue {:7.2}  wait {:8.2}  copy {:7.2}  issue+copy {:7.2}",
        of(|p| p[0] + p[1] + p[2]),
        of(|p| p[0]),
        of(|p| p[1]),
        of(|p| p[2]),
        of(|p| p[0] + p[2]),
    );
}

fn main() -> Result<(), Box<dyn Error>> {
    let instance = VulkanInstance::new()?;
    let adapter = instance
        .request_adapter(AdapterRequest::default())
        .ok_or("no Vulkan adapter")?;
    println!("{}, {RUNS} runs", adapter.info().name);
    let device = adapter.open(DeviceRequest::default())?;
    let dev = device.as_ref();

    for (format, count) in [
        (Format::Rgba8Unorm, 256),
        (Format::Rgba8Unorm, 1024),
        (Format::Rgba32Float, 256),
    ] {
        let row = format.row_bytes(SIDE) as u32;
        let size = (row * SIDE) as usize;
        let data = vec![37u8; size];
        let mut tiles = Vec::with_capacity(count);
        for _ in 0..count {
            let texture = dev.create_texture(TextureDesc {
                width: SIDE,
                height: SIDE,
                depth: 1,
                format,
                usage: TextureUsage::SAMPLED
                    | TextureUsage::TRANSFER_SRC
                    | TextureUsage::TRANSFER_DST,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            })?;
            dev.queue_texture_writes(&[TextureWrite {
                texture,
                region: TextureRegion::rect(0, 0, SIDE, SIDE),
                data: &data,
                bytes_per_row: row,
            }])?;
            tiles.push(texture);
        }
        if let Some(upload) = dev.flush_texture_writes()? {
            upload.wait(Duration::MAX)?;
        }

        let mut out = vec![0u8; size * count];
        println!(
            "\n{count} tiles of {SIDE}x{SIDE} {format:?}, {} MiB",
            out.len() >> 20
        );
        // one unmeasured pass each, to create the staging
        one_by_one(dev, &tiles, row, &mut out)?;
        batched(dev, &tiles, row, &mut out)?;
        let mut single = Vec::with_capacity(RUNS);
        let mut batch = Vec::with_capacity(RUNS);
        for _ in 0..RUNS {
            single.push(one_by_one(dev, &tiles, row, &mut out)?);
            batch.push(batched(dev, &tiles, row, &mut out)?);
        }
        assert!(out.iter().all(|&b| b == 37));
        report("one by one", &single);
        report("batched", &batch);
        for tile in tiles {
            dev.destroy_texture(tile);
        }
    }
    Ok(())
}
