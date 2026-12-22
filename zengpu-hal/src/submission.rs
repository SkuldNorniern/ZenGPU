use std::any::Any;
use std::sync::Arc;
use std::time::Duration;

use crate::{GpuError, Result, UsageError};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SubmissionStatus {
    Pending,
    Complete,
}

/// The cycle id is caller-defined and never read by the backend. Real-time consumers use it to
/// reject completions from an older cycle.
///
/// Backends keep native resources and descriptor slots alive until completion. Destroying a
/// handle while work is pending invalidates it immediately, but native destruction and slot
/// reuse may be deferred.
pub trait GpuSubmission: Send + Sync {
    fn cycle_id(&self) -> u64;

    fn poll(&self) -> Result<SubmissionStatus>;

    /// Waits for the work to finish, or returns early on timeout.
    ///
    /// A timeout does not cancel the GPU work. The handle stays valid and can be polled or waited
    /// on again.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Timeout`](crate::GpuError::Timeout) on expiry.
    fn wait(&self, timeout: Duration) -> Result<()>;
}

pub type Submission = Box<dyn GpuSubmission>;

/// A point on one device's compute queue that another device of the same backend can wait for on
/// the GPU, without a host wait. From `GpuDevice::signal_fence`.
pub trait GpuFence: Send + Sync {
    fn as_any(&self) -> &dyn Any;
}

pub type Fence = Arc<dyn GpuFence>;

/// Completion point from `GpuDevice::signal_ticket` or `GpuDevice::submit_compute_async`.
/// Only valid on the device that issued it. `COMPLETE` is reached from the start.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct QueueTicket(u64);

impl QueueTicket {
    pub const COMPLETE: Self = Self(0);

    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn value(self) -> u64 {
        self.0
    }
}

/// Bytes are taken once the read has completed.
pub trait GpuReadback: GpuSubmission {
    /// Waits for completion if needed.
    fn into_bytes(self: Box<Self>) -> Result<Vec<u8>>;

    /// Waits for completion if needed.
    fn read_into(self: Box<Self>, dst: &mut [u8]) -> Result<()>;
}

pub type ReadSubmission = Box<dyn GpuReadback>;

/// Texel bytes of a batch of regions, kept in the backend's staging memory until drop.
pub trait GpuTextureReadback: GpuSubmission {
    /// Regions in the batch, in the order they were asked for.
    fn region_count(&self) -> usize;

    /// Region `index`, rows tightly packed, top row first. Borrows the staging memory, so nothing
    /// is copied. Waits for completion if needed. Fails past `region_count` or on device loss.
    fn bytes(&self, index: usize) -> Result<&[u8]>;

    /// Copies region `index` into `dst`, which must be exactly its size. Fails as `bytes` does.
    fn read_into(&self, index: usize, dst: &mut [u8]) -> Result<()> {
        let bytes = self.bytes(index)?;
        if dst.len() != bytes.len() {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                format!(
                    "region has {} bytes, destination has {}",
                    bytes.len(),
                    dst.len()
                ),
            )));
        }
        dst.copy_from_slice(bytes);
        Ok(())
    }
}

pub type TextureReadback = Box<dyn GpuTextureReadback>;

/// Synchronous and reference backends return a handle that is already complete.
pub struct CompletedSubmission {
    cycle_id: u64,
}

impl CompletedSubmission {
    pub fn new(cycle_id: u64) -> Self {
        Self { cycle_id }
    }
}

impl GpuSubmission for CompletedSubmission {
    fn cycle_id(&self) -> u64 {
        self.cycle_id
    }

    fn poll(&self) -> Result<SubmissionStatus> {
        Ok(SubmissionStatus::Complete)
    }

    fn wait(&self, _timeout: Duration) -> Result<()> {
        Ok(())
    }
}

/// Already complete. This is the case for synchronous and reference backends.
pub struct CompletedReadback {
    cycle_id: u64,
    bytes: Vec<u8>,
}

impl CompletedReadback {
    pub fn new(cycle_id: u64, bytes: Vec<u8>) -> Self {
        Self { cycle_id, bytes }
    }
}

impl GpuSubmission for CompletedReadback {
    fn cycle_id(&self) -> u64 {
        self.cycle_id
    }

    fn poll(&self) -> Result<SubmissionStatus> {
        Ok(SubmissionStatus::Complete)
    }

    fn wait(&self, _timeout: Duration) -> Result<()> {
        Ok(())
    }
}

impl GpuReadback for CompletedReadback {
    fn into_bytes(self: Box<Self>) -> Result<Vec<u8>> {
        Ok(self.bytes)
    }

    fn read_into(self: Box<Self>, dst: &mut [u8]) -> Result<()> {
        if dst.len() != self.bytes.len() {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                format!(
                    "readback has {} bytes, destination has {}",
                    self.bytes.len(),
                    dst.len()
                ),
            )));
        }
        dst.copy_from_slice(&self.bytes);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completed_readback_returns_bytes_and_rejects_wrong_sized_destinations() {
        let readback: ReadSubmission = Box::new(CompletedReadback::new(7, vec![1, 2, 3]));
        assert_eq!(readback.cycle_id(), 7);
        assert_eq!(readback.poll().unwrap(), SubmissionStatus::Complete);
        assert_eq!(readback.into_bytes().unwrap(), vec![1, 2, 3]);

        let readback: ReadSubmission = Box::new(CompletedReadback::new(8, vec![4, 5]));
        let mut dst = [0u8; 2];
        readback.read_into(&mut dst).unwrap();
        assert_eq!(dst, [4, 5]);

        for len in [0, 1, 3] {
            let readback: ReadSubmission = Box::new(CompletedReadback::new(1, vec![4, 5]));
            let mut dst = vec![9; len];
            assert!(readback.read_into(&mut dst).is_err());
            assert_eq!(dst, vec![9; len]);
        }
    }
}
