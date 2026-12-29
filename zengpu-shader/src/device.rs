//! The device the easy types share.

use std::ptr;
use std::sync::Arc;
use std::time::Duration;

use zengpu_hal::{GpuDevice, GpuError, Queue, Result, UsageError};

/// A device several owners share, as the easy types hold it.
pub type SharedDevice = Arc<dyn GpuDevice>;

/// Something that can hand out its device to own: `zengpu::Device`, or an `Arc<dyn GpuDevice>`.
pub trait DeviceRef {
    fn shared(&self) -> &SharedDevice;
}

impl DeviceRef for SharedDevice {
    fn shared(&self) -> &SharedDevice {
        self
    }
}

/// Waits for all work given to `device` so far.
pub fn finish(device: &dyn GpuDevice) -> Result<()> {
    for queue in [Queue::Main, Queue::Compute, Queue::Copy] {
        let last = device.submit(queue, &[], &[])?;
        device.wait(last, Duration::MAX)?;
    }
    Ok(())
}

#[inline]
pub(crate) fn same(a: &SharedDevice, b: &SharedDevice) -> bool {
    // the data alone: one device can have several vtables
    ptr::addr_eq(Arc::as_ptr(a), Arc::as_ptr(b))
}

#[cold]
pub(crate) fn foreign(param: &str) -> GpuError {
    invalid(format!("`{param}` is from another device"))
}

pub(crate) fn invalid(message: String) -> GpuError {
    GpuError::InvalidUsage(UsageError::BindingMismatch(message))
}
