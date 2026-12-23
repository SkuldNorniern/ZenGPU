//! Video decoding, with a stream made here whose samples are known.

use std::time::Duration;

use zengpu_hal::{
    Format, GpuDevice, TexDim, TextureDesc, TextureHandle, TextureRead, TextureRegion,
    TextureUsage, VideoCodec, VideoInfo, VideoPlanes,
};

/// Writes the bits of a NAL unit.
struct Unit {
    bytes: Vec<u8>,
    free: u32,
}

impl Unit {
    fn new(first: u8) -> Self {
        Self {
            bytes: vec![first],
            free: 0,
        }
    }

    fn bits(mut self, count: u32, value: u32) -> Self {
        for at in (0..count).rev() {
            if self.free == 0 {
                self.bytes.push(0);
                self.free = 8;
            }
            self.free -= 1;
            let last = self.bytes.last_mut().unwrap();
            *last |= ((value >> at & 1) as u8) << self.free;
        }
        self
    }

    fn codes(self, values: &[u32]) -> Self {
        values.iter().fold(self, |unit, value| {
            unit.bits(2 * (value + 1).ilog2() + 1, value + 1)
        })
    }

    fn samples(mut self, samples: impl Iterator<Item = u8>) -> Self {
        self.bytes.extend(samples);
        self.free = 0;
        self
    }

    fn end(self) -> Vec<u8> {
        self.bits(1, 1).bytes
    }
}

/// Macroblocks across and down.
const MBS: (usize, usize) = (10, 8);
/// The visible picture: two pixels cut off on the right and at the bottom.
const SIZE: (u32, u32) = (158, 126);

fn luma(x: usize, y: usize) -> u8 {
    (1 + (x * 3 + y * 5) % 250) as u8
}

fn chroma(plane: usize, x: usize, y: usize) -> u8 {
    (1 + (x * 7 + y * 2 + plane * 90) % 250) as u8
}

fn sequence() -> Vec<u8> {
    // Baseline, level 3, picture order as decoded, one reference
    Unit::new(0x67)
        .bits(24, 0x42_c0_1e)
        .codes(&[0, 0, 2, 1])
        .bits(1, 0)
        .codes(&[MBS.0 as u32 - 1, MBS.1 as u32 - 1])
        .bits(3, 0b111)
        .codes(&[0, 1, 0, 1])
        .bits(1, 0)
        .end()
}

fn picture_set() -> Vec<u8> {
    Unit::new(0x68)
        .codes(&[0, 0])
        .bits(2, 0)
        .codes(&[0, 0, 0])
        .bits(3, 0)
        .codes(&[0, 0, 0])
        .bits(3, 0b100)
        .end()
}

/// A key frame whose samples are stored as they are.
fn key_frame() -> Vec<u8> {
    let mut unit = Unit::new(0x65)
        .codes(&[0, 7, 0])
        .bits(4, 0)
        .codes(&[0])
        .bits(2, 0)
        .codes(&[0, 1]);
    for mb in 0..MBS.0 * MBS.1 {
        let (x, y) = (mb % MBS.0 * 16, mb / MBS.0 * 16);
        let lumas = (0..256).map(|i| luma(x + i % 16, y + i / 16));
        let chromas = (0..128).map(|i| chroma(i / 64, x / 2 + i % 8, y / 2 + i % 64 / 8));
        unit = unit.codes(&[25]).samples(lumas.chain(chromas));
    }
    unit.end()
}

/// A picture that repeats the one before.
fn repeat() -> Vec<u8> {
    Unit::new(0x41)
        .codes(&[0, 5, 0])
        .bits(4, 1)
        .bits(3, 0)
        .codes(&[0, 1, (MBS.0 * MBS.1) as u32])
        .end()
}

fn plane(dev: &dyn GpuDevice, format: Format, (width, height): (u32, u32)) -> TextureHandle {
    dev.create_texture(TextureDesc {
        width,
        height,
        depth: 1,
        format,
        usage: TextureUsage::TRANSFER_SRC | TextureUsage::TRANSFER_DST,
        samples: 1,
        dimension: TexDim::D2,
        mip_levels: 1,
        array_layers: 1,
    })
    .unwrap()
}

fn assert_picture(label: &str, dev: &dyn GpuDevice, planes: VideoPlanes, info: VideoInfo) {
    let (width, height) = info.chroma_size();
    let read = dev
        .read_textures(&[
            TextureRead::new(
                planes.luma,
                TextureRegion::rect(0, 0, info.width, info.height),
            ),
            TextureRead::new(planes.chroma, TextureRegion::rect(0, 0, width, height)),
        ])
        .unwrap();
    read.wait(Duration::from_secs(10)).unwrap();
    let mut found = vec![0; (info.width * info.height) as usize];
    read.read_into(0, &mut found).unwrap();
    let wide = info.width as usize;
    for (at, &sample) in found.iter().enumerate() {
        assert_eq!(sample, luma(at % wide, at / wide), "[{label}] luma {at}");
    }
    let mut found = vec![0; (2 * width * height) as usize];
    read.read_into(1, &mut found).unwrap();
    let wide = width as usize;
    for (at, pair) in found.chunks(2).enumerate() {
        let (x, y) = (at % wide, at / wide);
        assert_eq!(
            pair,
            [chroma(0, x, y), chroma(1, x, y)],
            "[{label}] chroma {at}"
        );
    }
}

/// Decodes H.264 on `dev`, opened with `Features::VIDEO_DECODE`: stored samples come back, and a
/// skipped picture repeats them.
///
/// # Panics
///
/// Panics on failure. `label` names the backend in the message.
pub fn run_video_suite(label: &str, dev: &dyn GpuDevice) {
    let (sps, pps, key, repeat) = (sequence(), picture_set(), key_frame(), repeat());
    let decoder = dev
        .create_video_decoder(VideoCodec::H264, &[&sps, &pps])
        .unwrap();
    let info = dev.video_info(decoder).unwrap();
    assert_eq!((info.width, info.height), SIZE);
    let make = || VideoPlanes {
        luma: plane(dev, Format::R8Unorm, SIZE),
        chroma: plane(dev, Format::Rg8Unorm, info.chroma_size()),
    };
    let (first, second) = (make(), make());

    // nothing to predict from yet
    assert!(dev.decode_video(decoder, &[&repeat], first).is_err());
    dev.decode_video(decoder, &[&sps, &pps, &key], first)
        .unwrap();
    dev.decode_video(decoder, &[&repeat], second).unwrap();
    assert_picture(label, dev, first, info);
    assert_picture(label, dev, second, info);

    dev.reset_video_decoder(decoder).unwrap();
    assert!(dev.decode_video(decoder, &[&repeat], first).is_err());
    dev.destroy_video_decoder(decoder);
    assert!(dev.decode_video(decoder, &[&key], first).is_err());
    for planes in [first, second] {
        dev.destroy_texture(planes.luma);
        dev.destroy_texture(planes.chroma);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zengpu_hal::{AdapterRequest, DeviceRequest, Features, GpuInstance};
    use zengpu_metal::MetalInstance;
    use zengpu_vulkan::VulkanInstance;

    /// Not every GPU decodes video.
    fn run(label: &str, instance: &dyn GpuInstance) {
        let request = DeviceRequest {
            required: Features::VIDEO_DECODE,
            ..DeviceRequest::default()
        };
        let adapter = instance.request_adapter(AdapterRequest::default());
        match adapter.map(|adapter| adapter.open(request)) {
            Some(Ok(dev)) => run_video_suite(label, &*dev),
            Some(Err(error)) => eprintln!("[{label}] skipped: {error}"),
            None => eprintln!("[{label}] skipped: no adapter"),
        }
    }

    #[test]
    fn vulkan_decodes_video() {
        if let Ok(instance) = VulkanInstance::new() {
            run("vulkan", &instance);
        }
    }

    #[test]
    fn metal_decodes_video() {
        run("metal", &MetalInstance::new());
    }
}
