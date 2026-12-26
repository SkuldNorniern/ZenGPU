//! Hardware video decoding boundary.
//!
//! A backend decodes on the GPU's video unit or refuses. Nothing falls back to the CPU. Containers,
//! timing and output order are the caller's.

use crate::{Format, TextureHandle};

/// Video compression format.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VideoCodec {
    /// Progressive, 8-bit, 4:2:0: Baseline without slice groups, Main and High.
    H264,
    /// Profile 0, and 10 bits of profile 2 on GPUs that decode it: 4:2:0.
    Vp9,
    /// Profile 0: 8-bit, and 10-bit on GPUs that decode it, 4:2:0.
    Av1,
}

/// What a device decodes of one codec.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoDecodeCaps {
    pub max_width: u32,
    pub max_height: u32,
}

impl VideoDecodeCaps {
    pub fn new(max_width: u32, max_height: u32) -> Self {
        Self {
            max_width,
            max_height,
        }
    }
}

/// Matrix that turns a video's samples to RGB.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VideoMatrix {
    /// Not told. Players take [`Bt601`](Self::Bt601) up to 576 rows, [`Bt709`](Self::Bt709) above.
    #[default]
    Unspecified,
    Bt601,
    Bt709,
    Bt2020,
}

/// How a video's samples stand for light.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VideoTransfer {
    /// Not told. VP9 never does, its container may.
    #[default]
    Unspecified,
    /// As most video: BT.709 and those close to it.
    Sdr,
    /// HDR of up to 10,000 nits (SMPTE ST 2084).
    Pq,
    /// HDR relative to the screen (hybrid log-gamma).
    Hlg,
}

impl VideoTransfer {
    /// The one of a `transfer_characteristics` code, as H.264 and AV1 have it.
    pub fn from_code(code: u8) -> Self {
        match code {
            16 => Self::Pq,
            18 => Self::Hlg,
            1 | 4..=15 => Self::Sdr,
            _ => Self::Unspecified,
        }
    }
}

/// A video, as its parameter sets tell.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoInfo {
    /// Width of the visible picture, in pixels.
    pub width: u32,
    /// Height of the visible picture, in pixels.
    pub height: u32,
    pub matrix: VideoMatrix,
    /// Samples use 0 to 255, not 16 to 235.
    pub full_range: bool,
    /// Bits of a sample, 8 or 10. Values here are for 8.
    pub depth: u8,
    pub transfer: VideoTransfer,
}

impl VideoInfo {
    /// 8 bits, of a transfer that is not told.
    pub fn new((width, height): (u32, u32), matrix: VideoMatrix, full_range: bool) -> Self {
        Self {
            width,
            height,
            matrix,
            full_range,
            depth: 8,
            transfer: VideoTransfer::Unspecified,
        }
    }

    pub fn with_depth(self, depth: u8) -> Self {
        Self { depth, ..self }
    }

    pub fn with_transfer(self, transfer: VideoTransfer) -> Self {
        Self { transfer, ..self }
    }

    /// Formats of the luma and the chroma texture.
    pub fn plane_formats(&self) -> [Format; 2] {
        if self.depth > 8 {
            [Format::R16Unorm, Format::Rg16Unorm]
        } else {
            [Format::R8Unorm, Format::Rg8Unorm]
        }
    }

    /// Width and height of the chroma texture: half the picture, rounded up.
    pub fn chroma_size(&self) -> (u32, u32) {
        (self.width.div_ceil(2), self.height.div_ceil(2))
    }
}

/// Textures a picture is decoded into, of [`VideoInfo::plane_formats`]. Both need `TRANSFER_DST`.
///
/// Samples of 10 bits are the highest of 16, and the others are 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoPlanes {
    /// Of the size in [`VideoInfo`].
    pub luma: TextureHandle,
    /// Cb then Cr, of [`VideoInfo::chroma_size`].
    pub chroma: TextureHandle,
}
