//! What ZenGPU's backends read of a video stream themselves: its headers, and which pictures later
//! ones are predicted from. The video unit does the rest.
//!
//! For the backends only, with no stable API. Apps decode through
//! [`GpuDevice::decode_video`](zengpu_hal::GpuDevice). Each codec is a feature, so a build
//! leaves out the ones it does not use.

#[cfg(feature = "av1")]
#[doc(hidden)]
pub mod av1;
#[cfg(feature = "h264")]
#[doc(hidden)]
pub mod h264;
#[cfg(feature = "vp9")]
#[doc(hidden)]
pub mod vp9;
