//! What ZenGPU's backends read of a video stream themselves: its headers, and which pictures later
//! ones are predicted from. The video unit does the rest.
//!
//! For the backends. Apps decode through [`GpuDevice::decode_video`](zengpu_hal::GpuDevice).

pub mod av1;
pub mod h264;
pub mod vp9;
