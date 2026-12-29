use std::any::Any;
use std::mem::forget;
use std::time::Duration;

use crate::{GpuError, Pending, Result};

/// Caller-owned host storage. HIP allocations are pinned; the default storage is a `Vec<u8>`.
/// Transfer handles own this storage until completion, so even forgetting a handle is safe.
pub trait GpuHostBuffer: Any + Send + Sync {
    fn as_bytes(&self) -> &[u8];
    fn as_bytes_mut(&mut self) -> &mut [u8];

    fn is_pinned(&self) -> bool {
        false
    }
}

pub type HostBuffer = Box<dyn GpuHostBuffer>;

impl GpuHostBuffer for Vec<u8> {
    fn as_bytes(&self) -> &[u8] {
        self
    }

    fn as_bytes_mut(&mut self) -> &mut [u8] {
        self
    }
}

/// A transfer into or out of caller-provided host storage. Wait, then take the same
/// allocation back with `into_host`. Dropping a pending transfer waits for completion.
pub struct HostTransfer {
    work: Option<Box<dyn Pending>>,
    host: Option<HostBuffer>,
}

impl HostTransfer {
    /// For backends. `work` must cover every GPU access to `host`.
    pub fn new(work: Box<dyn Pending>, host: HostBuffer) -> Self {
        Self {
            work: Some(work),
            host: Some(host),
        }
    }

    /// A transfer that is over already.
    pub fn done(host: HostBuffer) -> Self {
        Self {
            work: None,
            host: Some(host),
        }
    }

    /// Whether the GPU is done. Never waits.
    pub fn is_done(&self) -> Result<bool> {
        self.work.as_ref().map_or(Ok(true), |work| work.is_done())
    }

    /// Fails with `GpuError::Timeout` once `timeout` is over; it can be waited for again.
    pub fn wait(&self, timeout: Duration) -> Result<()> {
        self.work.as_ref().map_or(Ok(()), |work| work.wait(timeout))
    }

    /// Waits for completion and returns the original allocation for reading or reuse.
    pub fn into_host(mut self) -> Result<HostBuffer> {
        self.wait(Duration::MAX)?;
        self.host.take().ok_or(GpuError::DeviceLost)
    }
}

impl Drop for HostTransfer {
    fn drop(&mut self) {
        if self.host.is_some()
            && self.wait(Duration::MAX).is_err()
            && let Some(host) = self.host.take()
        {
            // A failed wait cannot prove that DMA stopped using the allocation.
            forget(host);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TrackedHost(Vec<u8>, Arc<AtomicUsize>);
    impl GpuHostBuffer for TrackedHost {
        fn as_bytes(&self) -> &[u8] {
            &self.0
        }
        fn as_bytes_mut(&mut self) -> &mut [u8] {
            &mut self.0
        }
    }
    impl Drop for TrackedHost {
        fn drop(&mut self) {
            assert_eq!(
                self.1.fetch_or(2, Ordering::SeqCst),
                1,
                "freed before completion"
            );
        }
    }

    struct Work(Arc<AtomicUsize>, bool);
    impl Pending for Work {
        fn is_done(&self) -> Result<bool> {
            Ok(self.0.load(Ordering::SeqCst) != 0)
        }
        fn wait(&self, timeout: Duration) -> Result<()> {
            if self.1 {
                return Err(GpuError::DeviceLost);
            }
            if timeout == Duration::ZERO {
                return Err(GpuError::Timeout);
            }
            self.0.store(1, Ordering::SeqCst);
            Ok(())
        }
    }

    fn transfer(fail: bool) -> (HostTransfer, Arc<AtomicUsize>, usize) {
        let state = Arc::new(AtomicUsize::new(0));
        let bytes = vec![1, 2, 3];
        let ptr = bytes.as_ptr() as usize;
        let host = Box::new(TrackedHost(bytes, Arc::clone(&state)));
        let sub = Box::new(Work(Arc::clone(&state), fail));
        (HostTransfer::new(sub, host), state, ptr)
    }

    #[test]
    fn timeout_preserves_storage_and_into_host_returns_original_allocation() {
        let (transfer, state, ptr) = transfer(false);
        assert!(!transfer.is_done().unwrap());
        assert!(matches!(
            transfer.wait(Duration::ZERO),
            Err(GpuError::Timeout)
        ));
        assert_eq!(state.load(Ordering::SeqCst), 0);
        let host = transfer.into_host().unwrap();
        assert_eq!(host.as_bytes().as_ptr() as usize, ptr);
        assert_eq!(host.as_bytes(), [1, 2, 3]);
        drop(host);
        assert_eq!(state.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn dropping_pending_transfer_waits_before_releasing_storage() {
        let (transfer, state, _) = transfer(false);
        drop(transfer);
        assert_eq!(state.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn failed_wait_keeps_possibly_in_flight_storage_alive() {
        let (transfer, state, _) = transfer(true);
        drop(transfer);
        assert_eq!(state.load(Ordering::SeqCst), 0);
    }
}
