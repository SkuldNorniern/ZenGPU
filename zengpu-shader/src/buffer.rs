//! A typed buffer that frees itself.

use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::marker::PhantomData;
use std::mem::zeroed;
use std::ops::Range;
use std::sync::Arc;

use zengpu_hal::{
    BufferDesc, BufferHandle, BufferUsage, GpuError, MemoryUsage, Owned, Pod, Result, as_bytes,
    as_bytes_mut, marker,
};

use crate::device::{DeviceRef, SharedDevice, foreign, invalid, same};

/// `len` values of `T` in GPU memory, for a kernel param `device buffer<T>`. Freed on drop, once
/// the GPU is done with it.
///
/// The GPU writes it through a shared reference: [`Self::read`] and [`Self::write`] order
/// themselves after the kernels started before.
pub struct Buffer<T> {
    handle: Owned<marker::Buffer, SharedDevice>,
    device: SharedDevice,
    len: usize,
    items: PhantomData<fn() -> T>,
}

impl<T: Pod> Buffer<T> {
    /// Room for `len` values. They are unspecified until written.
    pub fn new(device: &impl DeviceRef, len: usize) -> Result<Self> {
        let device = device.shared();
        // whole words, which is what kernels on packed elements access
        let size = len
            .max(1)
            .checked_mul(size_of::<T>())
            .and_then(|bytes| (bytes as u64).checked_next_multiple_of(4))
            .ok_or(GpuError::OutOfMemory(MemoryUsage::GpuOnly))?;
        let handle = device.create_buffer(BufferDesc {
            size,
            usage: BufferUsage::STORAGE
                | BufferUsage::READBACK
                | BufferUsage::TRANSFER_SRC
                | BufferUsage::TRANSFER_DST,
            memory: MemoryUsage::GpuOnly,
        })?;
        Ok(Self {
            handle: Owned::new(Arc::clone(device), handle),
            device: Arc::clone(device),
            len,
            items: PhantomData,
        })
    }

    /// A buffer that holds a copy of `values`.
    pub fn from_slice(device: &impl DeviceRef, values: &[T]) -> Result<Self> {
        let buffer = Self::new(device, values.len())?;
        buffer.write(values)?;
        Ok(buffer)
    }

    /// Replaces the first `values.len()` values, after the kernels that use them.
    pub fn write(&self, values: &[T]) -> Result<()> {
        self.write_at(0, values)
    }

    /// Replaces `values.len()` values from the one at `start` on.
    pub fn write_at(&self, start: usize, values: &[T]) -> Result<()> {
        let offset = self.offset(start, values.len())?;
        if values.is_empty() {
            return Ok(());
        }
        self.device
            .write_buffer(*self.handle, offset, as_bytes(values))
    }

    /// All values, once the kernels that write them are done.
    pub fn read(&self) -> Result<Vec<T>> {
        self.read_range(0..self.len)
    }

    /// The values of `range` alone.
    pub fn read_range(&self, range: Range<usize>) -> Result<Vec<T>> {
        // checked before the memory for them is made
        self.offset(range.start, range.len())?;
        // SAFETY: any bytes, zeros too, are a valid `T: Pod`.
        let mut values = vec![unsafe { zeroed() }; range.len()];
        self.read_into(range.start, &mut values)?;
        Ok(values)
    }

    /// `values.len()` values from the one at `start` on, into memory you have.
    pub fn read_into(&self, start: usize, values: &mut [T]) -> Result<()> {
        let offset = self.offset(start, values.len())?;
        if values.is_empty() {
            return Ok(());
        }
        self.device
            .read_buffer_into(*self.handle, offset, as_bytes_mut(values))
    }

    /// Byte offset of `start`, with `len` values there.
    pub(crate) fn offset(&self, start: usize, len: usize) -> Result<u64> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(invalid(format!(
                "{len} values at {start} of a buffer of {}",
                self.len
            )));
        }
        Ok((start * size_of::<T>()) as u64)
    }
}

impl<T> Buffer<T> {
    /// Number of values.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// For the raw HAL. The buffer stays owned here.
    pub fn handle(&self) -> BufferHandle {
        *self.handle
    }

    /// Its slot for a kernel of `device`, where it is bound to `param`.
    #[doc(hidden)]
    #[inline]
    pub fn slot(&self, device: &SharedDevice, param: &str) -> Result<u32> {
        if same(&self.device, device) {
            Ok(self.handle.index())
        } else {
            Err(foreign(param))
        }
    }
}

impl<T> Debug for Buffer<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("Buffer")
            .field("handle", &*self.handle)
            .field("len", &self.len)
            .finish()
    }
}
