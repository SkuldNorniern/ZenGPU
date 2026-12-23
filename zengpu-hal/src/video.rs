//! Hardware video decoding boundary.
//!
//! A backend decodes on the GPU's video unit or refuses. Nothing falls back to the CPU. Containers,
//! timing and output order are the caller's.

use crate::TextureHandle;

/// Video compression format.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VideoCodec {
    /// Progressive, 8-bit, 4:2:0: Baseline without slice groups, Main and High.
    H264,
    /// Profile 0: 8-bit, 4:2:0.
    Vp9,
    /// Profile 0: 8-bit, 4:2:0.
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
}

impl VideoInfo {
    pub fn new((width, height): (u32, u32), matrix: VideoMatrix, full_range: bool) -> Self {
        Self {
            width,
            height,
            matrix,
            full_range,
        }
    }

    /// Width and height of the chroma texture: half the picture, rounded up.
    pub fn chroma_size(&self) -> (u32, u32) {
        (self.width.div_ceil(2), self.height.div_ceil(2))
    }
}

/// Textures a picture is decoded into. Both need `TRANSFER_DST`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoPlanes {
    /// `R8Unorm`, of the size in [`VideoInfo`].
    pub luma: TextureHandle,
    /// `Rg8Unorm` with Cb then Cr, of [`VideoInfo::chroma_size`].
    pub chroma: TextureHandle,
}
