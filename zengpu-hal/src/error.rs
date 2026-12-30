//! Enum-based errors with no external crates, and no raw backend types.

use core::fmt::{Display, Formatter, Result as FmtResult};
use core::result::Result as CoreResult;
use std::error::Error;

use crate::types::{Features, MemoryUsage};

pub type Result<T> = CoreResult<T, GpuError>;

#[derive(Debug)]
#[non_exhaustive]
pub enum GpuError {
    DeviceLost,
    /// The process that shares a timeline is gone. This device still works.
    PeerLost,
    /// A bounded wait expired. The work may still be running.
    Timeout,
    OutOfMemory(MemoryUsage),
    UnsupportedFeatures(Features),
    Unsupported(String),
    /// Used without the creation usage it needs (see `UsageError`). The validation layer
    /// raises this.
    InvalidUsage(UsageError),
    ShaderCompile(String),
    PipelineCreation(String),
    Dispatch(String),
    Surface(SurfaceError),
    /// A video that cannot be decoded: damaged, or not started at a key frame.
    Video(String),
    /// An opaque, backend-tagged error. Carries a message, never a raw handle.
    Backend(String),
}

/// Most of these are caught by the validation layer before they reach the driver.
#[derive(Debug)]
#[non_exhaustive]
pub enum UsageError {
    /// A handle whose generation no longer matches its slot (use-after-free).
    StaleHandle {
        index: u32,
        expected_gen: u32,
        actual_gen: u32,
    },
    MissingUsage {
        resource: &'static str,
        needed: &'static str,
    },
    BindingMismatch(String),
    /// A command where it can't be recorded: outside its pass, with nothing bound, or past a limit.
    Recording(String),
    /// A kernel read or wrote past an end, as `index-checks` found.
    IndexOutOfRange {
        kernel: &'static str,
        /// The buffer or array.
        name: &'static str,
        index: u32,
        len: usize,
        /// `global_id` of the thread, the first to say so.
        thread: [u32; 3],
    },
}

#[derive(Debug)]
#[non_exhaustive]
pub enum SurfaceError {
    /// The surface is no longer usable and must be recreated.
    Lost,
    /// The swapchain is out of date, e.g. after a resize, and must be reconfigured.
    Outdated,
    Timeout,
    OutOfMemory,
}

impl Display for GpuError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            GpuError::DeviceLost => write!(f, "device lost"),
            GpuError::PeerLost => write!(f, "the process sharing a timeline is gone"),
            GpuError::Timeout => write!(f, "operation timed out"),
            GpuError::OutOfMemory(usage) => write!(f, "out of memory ({usage:?})"),
            GpuError::UnsupportedFeatures(features) => {
                write!(f, "unsupported features: {features:?}")
            }
            GpuError::Unsupported(msg) => write!(f, "unsupported: {msg}"),
            GpuError::InvalidUsage(e) => write!(f, "invalid usage: {e}"),
            GpuError::ShaderCompile(msg) => write!(f, "shader compile error: {msg}"),
            GpuError::PipelineCreation(msg) => write!(f, "pipeline creation error: {msg}"),
            GpuError::Dispatch(msg) => write!(f, "dispatch error: {msg}"),
            GpuError::Surface(e) => write!(f, "surface error: {e}"),
            GpuError::Video(msg) => write!(f, "video error: {msg}"),
            GpuError::Backend(msg) => write!(f, "backend error: {msg}"),
        }
    }
}

impl Display for UsageError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            UsageError::StaleHandle {
                index,
                expected_gen,
                actual_gen,
            } => write!(
                f,
                "stale handle (index {index}, gen {expected_gen} != slot gen {actual_gen}) \
                : use after free"
            ),
            UsageError::IndexOutOfRange {
                kernel,
                name,
                index,
                len,
                thread,
            } => write!(
                f,
                "kernel `{kernel}`: `{name}[{index}]` is past its {len}, in thread {thread:?}"
            ),
            UsageError::MissingUsage { resource, needed } => {
                write!(f, "{resource} was created without {needed} usage")
            }
            UsageError::BindingMismatch(msg) => write!(f, "binding mismatch: {msg}"),
            UsageError::Recording(msg) => write!(f, "command list: {msg}"),
        }
    }
}

impl Display for SurfaceError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        let s = match self {
            SurfaceError::Lost => "surface lost",
            SurfaceError::Outdated => "surface out of date",
            SurfaceError::Timeout => "surface acquire timed out",
            SurfaceError::OutOfMemory => "surface out of memory",
        };
        f.write_str(s)
    }
}

impl Error for GpuError {}

impl From<SurfaceError> for GpuError {
    fn from(e: SurfaceError) -> Self {
        GpuError::Surface(e)
    }
}
impl From<UsageError> for GpuError {
    fn from(e: UsageError) -> Self {
        GpuError::InvalidUsage(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_handle_message_is_actionable() {
        let e = GpuError::from(UsageError::StaleHandle {
            index: 12,
            expected_gen: 1,
            actual_gen: 2,
        });
        let msg = e.to_string();
        assert!(msg.contains("use after free"), "got: {msg}");
        assert!(msg.contains("12"));
    }
}
