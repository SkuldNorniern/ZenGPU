//! Pinned host blocks that stage async transfers.
//!
//! A queued copy needs DMA-able memory the caller's slice does not keep borrowed, so each transfer
//! leases a pinned block until its event completes. `hipHostMalloc` costs more than small copies,
//! so blocks are reused.

use std::ffi::c_void;
use std::ptr::{null_mut, write_bytes};
use std::slice;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use zengpu_hal::{GpuError, GpuHostBuffer, MemoryUsage, Result};

use crate::ffi::hipHostMalloc;
use crate::{HIP_ERROR_OUT_OF_MEMORY, HIP_HOST_MALLOC_PORTABLE, HipCore, alloc::FreeReaper, check};

pub(crate) struct HipHostBuffer {
    ptr: *mut u8,
    len: usize,
    core: Arc<HipCore>,
}

// SAFETY: uniquely owned pinned storage; safe access is through slices, and transfers consume it.
unsafe impl Send for HipHostBuffer {}
unsafe impl Sync for HipHostBuffer {}

impl HipHostBuffer {
    pub(crate) fn new(core: Arc<HipCore>, len: usize) -> Result<Self> {
        if len > isize::MAX as usize {
            return Err(GpuError::OutOfMemory(MemoryUsage::Readback));
        }
        core.activate()?;
        let mut ptr = null_mut();
        // SAFETY: HIP initializes the output pointer to an allocation usable by every device.
        let rc = unsafe { hipHostMalloc(&mut ptr, len.max(1), HIP_HOST_MALLOC_PORTABLE) };
        if rc == HIP_ERROR_OUT_OF_MEMORY {
            return Err(GpuError::OutOfMemory(MemoryUsage::Readback));
        }
        core.check(rc, "hipHostMalloc")?;
        if ptr.is_null() {
            return Err(GpuError::OutOfMemory(MemoryUsage::Readback));
        }
        // SAFETY: newly allocated storage is exclusively owned and holds at least len bytes.
        unsafe { write_bytes(ptr.cast::<u8>(), 0, len) };
        Ok(Self {
            ptr: ptr.cast(),
            len,
            core,
        })
    }

    pub(crate) fn ptr(&self) -> *mut u8 {
        self.ptr
    }
    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

impl GpuHostBuffer for HipHostBuffer {
    fn as_bytes(&self) -> &[u8] {
        // SAFETY: storage is initialized and cannot be accessed by DMA while caller owns it.
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }

    fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: mutable ownership excludes other CPU access and transfers consume the buffer.
        unsafe { slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    fn is_pinned(&self) -> bool {
        true
    }
}

impl Drop for HipHostBuffer {
    fn drop(&mut self) {
        self.core.reaper.free_host_later(self.ptr.cast());
    }
}

/// Smallest block size. Smaller transfers share this size class.
const MIN_BLOCK: usize = 64 << 10;
/// Bytes of free blocks kept for reuse. Anything beyond goes back to HIP.
const KEEP_BYTES: usize = 256 << 20;

struct Block {
    ptr: *mut u8,
    cap: usize,
}

pub(crate) struct PinnedPool {
    free: Mutex<Vec<Block>>,
    reaper: Arc<FreeReaper>,
}

// SAFETY: blocks are plain pinned host allocations, owned here or by one lease.
unsafe impl Send for PinnedPool {}
unsafe impl Sync for PinnedPool {}

fn block_size(len: usize) -> usize {
    len.max(MIN_BLOCK).next_power_of_two()
}

impl PinnedPool {
    pub(crate) fn new(reaper: Arc<FreeReaper>) -> Self {
        Self {
            free: Mutex::new(Vec::new()),
            reaper,
        }
    }

    /// Leases a block of at least `len` bytes. The device must be current.
    pub(crate) fn lease(self: &Arc<Self>, len: usize) -> Result<PinnedLease> {
        let cap = block_size(len);
        let reused = {
            let mut free = self.free.lock().map_err(|_| GpuError::DeviceLost)?;
            free.iter()
                .position(|b| b.cap == cap)
                .map(|i| free.swap_remove(i))
        };
        let block = match reused {
            Some(block) => block,
            None => {
                let mut ptr: *mut c_void = null_mut();
                let mut rc = unsafe { hipHostMalloc(&mut ptr, cap, HIP_HOST_MALLOC_PORTABLE) };
                if rc == HIP_ERROR_OUT_OF_MEMORY {
                    self.trim(0);
                    self.reaper.wait_for_frees(Duration::from_secs(5));
                    rc = unsafe { hipHostMalloc(&mut ptr, cap, HIP_HOST_MALLOC_PORTABLE) };
                }
                check(rc, "hipHostMalloc (transfer staging)")?;
                Block {
                    ptr: ptr.cast(),
                    cap,
                }
            }
        };
        Ok(PinnedLease {
            block: Some(block),
            pool: Arc::clone(self),
        })
    }

    /// Frees cached blocks until at most `keep` bytes remain.
    pub(crate) fn trim(&self, keep: usize) {
        let Ok(mut free) = self.free.lock() else {
            return;
        };
        let mut total: usize = free.iter().map(|b| b.cap).sum();
        while total > keep {
            let Some(block) = free.pop() else { break };
            total -= block.cap;
            self.reaper.free_host_later(block.ptr.cast());
        }
    }
}

impl Drop for PinnedPool {
    fn drop(&mut self) {
        self.trim(0);
    }
}

/// Returns the block to the pool on drop.
pub(crate) struct PinnedLease {
    block: Option<Block>,
    pool: Arc<PinnedPool>,
}

// SAFETY: the lease is the block's only owner.
unsafe impl Send for PinnedLease {}
unsafe impl Sync for PinnedLease {}

impl PinnedLease {
    pub(crate) fn ptr(&self) -> *mut u8 {
        self.block.as_ref().map_or(null_mut(), |b| b.ptr)
    }

    /// Returns the bytes of this lease. The transfer using these bytes must have completed.
    pub(crate) fn bytes(&self, len: usize) -> &[u8] {
        let block = self.block.as_ref().expect("lease holds a block");
        assert!(len <= block.cap);
        // SAFETY: the block holds `cap` bytes and nothing else writes it.
        unsafe { slice::from_raw_parts(block.ptr, len) }
    }
}

impl Drop for PinnedLease {
    fn drop(&mut self) {
        let Some(block) = self.block.take() else {
            return;
        };
        let Ok(mut free) = self.pool.free.lock() else {
            self.pool.reaper.free_host_later(block.ptr.cast());
            return;
        };
        let total: usize = free.iter().map(|b| b.cap).sum();
        if total + block.cap <= KEEP_BYTES {
            free.push(block);
        } else {
            drop(free);
            self.pool.reaper.free_host_later(block.ptr.cast());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_classes() {
        assert_eq!(block_size(1), MIN_BLOCK);
        assert_eq!(block_size(MIN_BLOCK), MIN_BLOCK);
        assert_eq!(block_size(MIN_BLOCK + 1), 2 * MIN_BLOCK);
        assert_eq!(block_size(5 << 20), 8 << 20);
    }
}
