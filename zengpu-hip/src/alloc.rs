//! Device memory beyond plain `hipMalloc`/`hipFree`.
//!
//! - `hipFree` synchronizes the whole device. Frees run on one background thread, and only that
//!   thread waits for the running kernel.
//! - `hipMalloc` plus `hipFree` of 2 MiB and up costs 160-2300 µs. Each device caches freed blocks
//!   (4 KiB and up, within a byte budget) for reuse by similar-sized allocations. Reuse stays on
//!   the device's stream, so it is ordered after earlier uses.
//!
//! `hipMallocAsync` would cover both, but on ROCm 7.2 it deadlocked when a pool allocation had to
//! grow while other device handles ran kernels on the same GPU.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::take;
use std::sync::Arc;
use std::sync::mpsc::{Sender, channel};
use std::thread::{Builder, JoinHandle};
use std::time::Duration;

use zengpu_hal::{GpuError, Result};

use crate::ffi::{hipFree, hipHostFree, hipSetDevice};

/// Smallest block worth caching; smaller ones go straight back to HIP.
pub(crate) const CACHE_MIN_BYTES: usize = 4 << 10;

pub(crate) struct BlockCache {
    blocks: BTreeMap<usize, Vec<usize>>,
    bytes: usize,
    limit: usize,
}

impl BlockCache {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            blocks: BTreeMap::new(),
            bytes: 0,
            limit,
        }
    }

    /// Returns the smallest block in `size` to `size + size / 4`, with its size.
    pub(crate) fn take(&mut self, size: usize) -> Option<(*mut c_void, usize)> {
        let max = size.saturating_add(size / 4);
        let (&block, ptrs) = self.blocks.range_mut(size..=max).next()?;
        let ptr = ptrs.pop()?;
        if ptrs.is_empty() {
            self.blocks.remove(&block);
        }
        self.bytes -= block;
        Some((ptr as *mut c_void, block))
    }

    /// Returns `false` when the cache is full, and the caller must free the block.
    pub(crate) fn put(&mut self, ptr: *mut c_void, block: usize) -> bool {
        if block < CACHE_MIN_BYTES || self.bytes + block > self.limit {
            return false;
        }
        self.blocks.entry(block).or_default().push(ptr as usize);
        self.bytes += block;
        true
    }

    pub(crate) fn drain(&mut self) -> Vec<*mut c_void> {
        self.bytes = 0;
        take(&mut self.blocks)
            .into_values()
            .flatten()
            .map(|ptr| ptr as *mut c_void)
            .collect()
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

enum Free {
    Device(usize),
    Host(usize),
    Drain(Sender<()>),
}

/// Owned by the device and every pool that can enqueue a free during destruction.
pub(crate) struct FreeReaper {
    ordinal: i32,
    sender: Option<Sender<Free>>,
    worker: Option<JoinHandle<()>>,
}

impl FreeReaper {
    pub(crate) fn new(ordinal: i32) -> Result<Arc<Self>> {
        let (sender, receiver) = channel();
        let worker = Builder::new()
            .name("zengpu-hip-free".into())
            .spawn(move || {
                for free in receiver {
                    // SAFETY: pointers are uniquely owned by this queue; their device is current.
                    unsafe {
                        hipSetDevice(ordinal);
                        match free {
                            Free::Device(ptr) => {
                                hipFree(ptr as *mut c_void);
                            }
                            Free::Host(ptr) => {
                                hipHostFree(ptr as *mut c_void);
                            }
                            Free::Drain(done) => {
                                let _ = done.send(());
                            }
                        }
                    }
                }
            })
            .map_err(|e| GpuError::Backend(format!("hip: cannot start free reaper: {e}")))?;
        Ok(Arc::new(Self {
            ordinal,
            sender: Some(sender),
            worker: Some(worker),
        }))
    }

    pub(crate) fn free_later(&self, ptr: *mut c_void) {
        self.send(Free::Device(ptr as usize));
    }

    pub(crate) fn free_host_later(&self, ptr: *mut c_void) {
        self.send(Free::Host(ptr as usize));
    }

    fn send(&self, free: Free) {
        let Some(sender) = &self.sender else { return };
        if let Err(error) = sender.send(free) {
            // SAFETY: failed sends return ownership of the allocation to this thread.
            unsafe {
                hipSetDevice(self.ordinal);
                match error.0 {
                    Free::Device(ptr) => {
                        hipFree(ptr as *mut c_void);
                    }
                    Free::Host(ptr) => {
                        hipHostFree(ptr as *mut c_void);
                    }
                    Free::Drain(_) => {}
                }
            }
        }
    }

    pub(crate) fn wait_for_frees(&self, timeout: Duration) -> bool {
        let (done, receiver) = channel();
        self.send(Free::Drain(done));
        receiver.recv_timeout(timeout).is_ok()
    }
}

impl Drop for FreeReaper {
    fn drop(&mut self) {
        // Closing the last producer drains the queue before the worker exits.
        self.sender.take();
        if let Some(worker) = self.worker.take()
            && worker.join().is_err()
        {
            log::error!("hip: free reaper panicked");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn last_producer_joins_worker_after_draining_every_free() {
        use std::sync::Mutex;
        use std::thread::spawn;
        let (sender, receiver) = channel();
        let freed = Arc::new(Mutex::new(Vec::new()));
        let worker_freed = Arc::clone(&freed);
        let worker = spawn(move || {
            for free in receiver {
                match free {
                    Free::Device(ptr) | Free::Host(ptr) => worker_freed.lock().unwrap().push(ptr),
                    Free::Drain(done) => {
                        let _ = done.send(());
                    }
                }
            }
        });
        let reaper = Arc::new(FreeReaper {
            ordinal: 0,
            sender: Some(sender),
            worker: Some(worker),
        });
        let pool_owner = Arc::clone(&reaper);
        reaper.free_later(p(1));
        drop(reaper);
        // A pool destroyed after its device can still enqueue a host free.
        pool_owner.free_host_later(p(2));
        drop(pool_owner);
        assert_eq!(*freed.lock().unwrap(), [1, 2]);
    }

    fn p(n: usize) -> *mut c_void {
        n as *mut c_void
    }

    #[test]
    fn cache_reuses_close_sizes_only() {
        let mut cache = BlockCache::new(64 << 20);
        assert!(!cache.put(p(1), 1 << 10), "below the caching floor");
        assert!(cache.put(p(0x1000), 8 << 20));
        assert!(cache.put(p(0x2000), 4 << 20));
        assert_eq!(cache.bytes(), 12 << 20);

        assert_eq!(cache.take(4 << 20), Some((p(0x2000), 4 << 20)));
        assert_eq!(cache.take(5 << 20), None);
        assert_eq!(cache.take(7 << 20), Some((p(0x1000), 8 << 20)));
        assert_eq!(cache.bytes(), 0);
    }

    #[test]
    fn cache_respects_its_limit_and_drains() {
        let mut cache = BlockCache::new(10 << 20);
        assert!(cache.put(p(1), 8 << 20));
        assert!(!cache.put(p(2), 4 << 20), "over the limit");
        assert!(cache.put(p(3), 2 << 20));
        let mut drained = cache.drain();
        drained.sort();
        assert_eq!(drained, vec![p(1), p(3)]);
        assert_eq!(cache.bytes(), 0);
        assert_eq!(cache.take(2 << 20), None);
    }
}
