//! The Metal backend proper, on macOS and iOS.

mod command;
mod compute;
mod convert;
mod count;
mod device;
mod instance;
mod pipeline;
mod readback;
mod shared;
mod submission;
mod surface;
mod table;
mod timestamps;
mod video;

pub use command::MetalCommandList;
pub use device::MetalDevice;
pub use instance::{MetalAdapter, MetalInstance};
pub use surface::{MetalFrame, MetalSurface};
