use std::any::Any;
use std::mem::forget;
use std::time::Duration;

use crate::{GpuError, GpuSubmission, Result, Submission, SubmissionStatus};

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

/// A transfer into or out of caller-provided host storage. Poll or wait, then take the same
/// allocation back with `into_host`. Dropping a pending transfer waits for completion.
pub struct HostTransfer {
    submission: Submission,
    host: Option<HostBuffer>,
}

impl HostTransfer {
    /// Backend constructor. `submission` must cover every GPU access to `host`.
    pub fn new(submission: Submission, host: HostBuffer) -> Self {
        Self {
            submission,
            host: Some(host),
        }
    }

    pub fn poll(&self) -> Result<SubmissionStatus> {
        self.submission.poll()
    }

    pub fn wait(&self, timeout: Duration) -> Result<()> {
        self.submission.wait(timeout)
    }

    /// Waits for completion and returns the original allocation for reading or reuse.
    pub fn into_host(mut self) -> Result<HostBuffer> {
        self.wait(Duration::MAX)?;
        self.host.take().ok_or(GpuError::DeviceLost)
    }
}

impl GpuSubmission for HostTransfer {
    fn cycle_id(&self) -> u64 {
        self.submission.cycle_id()
    }

    fn poll(&self) -> Result<SubmissionStatus> {
        self.poll()
    }

    fn wait(&self, timeout: Duration) -> Result<()> {
        self.wait(timeout)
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

    struct Pending(Arc<AtomicUsize>, bool);
    impl GpuSubmission for Pending {
        fn cycle_id(&self) -> u64 {
            7
        }
        fn poll(&self) -> Result<SubmissionStatus> {
            Ok(if self.0.load(Ordering::SeqCst) == 0 {
                SubmissionStatus::Pending
            } else {
                SubmissionStatus::Complete
            })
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
        let sub = Box::new(Pending(Arc::clone(&state), fail));
        (HostTransfer::new(sub, host), state, ptr)
    }

    #[test]
    fn timeout_preserves_storage_and_into_host_returns_original_allocation() {
        let (transfer, state, ptr) = transfer(false);
        assert_eq!(transfer.poll().unwrap(), SubmissionStatus::Pending);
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
