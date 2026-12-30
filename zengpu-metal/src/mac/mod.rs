//! The Metal backend proper, on macOS and iOS.

mod command;
mod compute;
mod convert;
mod count;
mod device;
mod instance;
mod offscreen;
mod pipeline;
mod readback;
mod submission;
mod surface;
mod table;
mod timestamps;
mod video;

pub use command::MetalCommandList;
pub use device::{DepthTarget, MetalDevice};
pub use instance::{MetalAdapter, MetalInstance};
pub use offscreen::OffscreenTarget;
pub use surface::{MetalFrame, MetalSurface};
