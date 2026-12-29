//! Work that owns bytes on the host. All other work ends at a [`Point`](crate::Point).

use std::time::Duration;

use crate::{GpuError, Result, UsageError};

/// Started work that keeps host memory until it is done. Drop it at any time: the memory outlives
/// the GPU's use of it.
pub trait Pending: Send + Sync {
    /// Whether the GPU is done. Never waits.
    fn is_done(&self) -> Result<bool>;

    /// Blocks until the GPU is done. Fails with [`GpuError::Timeout`] once `timeout` is over; the
    /// work goes on and can be waited for again.
    fn wait(&self, timeout: Duration) -> Result<()>;
}

/// Bytes are taken once the read has completed.
pub trait GpuReadback: Pending {
    /// Waits for completion if needed.
    fn into_bytes(self: Box<Self>) -> Result<Vec<u8>>;

    /// Waits for completion if needed.
    fn read_into(self: Box<Self>, dst: &mut [u8]) -> Result<()>;
}

pub type Readback = Box<dyn GpuReadback>;

/// Texel bytes of a batch of regions, kept in the backend's staging memory until drop.
pub trait GpuTextureReadback: Pending {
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

/// Bytes that are there already, from a backend that reads at once.
pub struct CompletedReadback {
    bytes: Vec<u8>,
}

impl CompletedReadback {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }
}

impl Pending for CompletedReadback {
    fn is_done(&self) -> Result<bool> {
        Ok(true)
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
        let readback: Readback = Box::new(CompletedReadback::new(vec![1, 2, 3]));
        assert!(readback.is_done().unwrap());
        assert_eq!(readback.into_bytes().unwrap(), vec![1, 2, 3]);

        let readback: Readback = Box::new(CompletedReadback::new(vec![4, 5]));
        let mut dst = [0u8; 2];
        readback.read_into(&mut dst).unwrap();
        assert_eq!(dst, [4, 5]);

        for len in [0, 1, 3] {
            let readback: Readback = Box::new(CompletedReadback::new(vec![4, 5]));
            let mut dst = vec![9; len];
            assert!(readback.read_into(&mut dst).is_err());
            assert_eq!(dst, vec![9; len]);
        }
    }
}
