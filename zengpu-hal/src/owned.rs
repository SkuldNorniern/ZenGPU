//! A handle that destroys its resource on drop.

use core::fmt::{Debug, Formatter, Result as FmtResult};
use core::ops::Deref;

use crate::device::GpuDevice;
use crate::handle::{Handle, marker};

mod sealed {
    use crate::device::GpuDevice;
    use crate::handle::Handle;

    /// How a kind of resource is destroyed.
    #[allow(unnameable_types)]
    pub trait Destroy: Sized {
        fn destroy<D: GpuDevice + ?Sized>(device: &D, handle: Handle<Self>);
    }
}
use sealed::Destroy;

macro_rules! destroy {
    ($($kind:ident => $call:ident,)*) => {
        $(
            impl Destroy for marker::$kind {
                fn destroy<D: GpuDevice + ?Sized>(device: &D, handle: Handle<Self>) {
                    device.$call(handle);
                }
            }
        )*
    };
}

destroy! {
    Buffer => destroy_buffer,
    Texture => destroy_texture,
    Sampler => destroy_sampler,
    Shader => destroy_shader,
    Pipeline => destroy_pipeline,
    VideoDecoder => destroy_video_decoder,
    SharedTimeline => destroy_shared_timeline,
}

/// Owns the resource behind a handle and destroys it on drop, so an early return leaks nothing.
/// Reads as the handle itself: `*owned` copies it out. Copies go stale once this drops.
///
/// `D` is a reference to the device or an `Arc` of it. Plain handles with `destroy_*` work as
/// before.
///
/// ```
/// # use zengpu_hal::{BufferDesc, GpuDevice, Owned, Result};
/// # fn example(device: &dyn GpuDevice, desc: BufferDesc) -> Result<()> {
/// let buffer = Owned::new(device, device.create_buffer(desc)?);
/// device.write_buffer(*buffer, 0, &[1, 2, 3, 4])?;
/// # Ok(())
/// # }
/// ```
pub struct Owned<K: Destroy, D: Deref<Target: GpuDevice>> {
    handle: Handle<K>,
    device: D,
    released: bool,
}

impl<K: Destroy, D: Deref<Target: GpuDevice>> Owned<K, D> {
    /// Takes over `handle`, which `device` made.
    pub fn new(device: D, handle: Handle<K>) -> Self {
        Self {
            handle,
            device,
            released: false,
        }
    }

    /// Gives the handle back without destroying it.
    pub fn release(mut self) -> Handle<K> {
        self.released = true;
        self.handle
    }
}

impl<K: Destroy, D: Deref<Target: GpuDevice>> Deref for Owned<K, D> {
    type Target = Handle<K>;

    fn deref(&self) -> &Handle<K> {
        &self.handle
    }
}

impl<K: Destroy, D: Deref<Target: GpuDevice>> Drop for Owned<K, D> {
    fn drop(&mut self) {
        if !self.released {
            K::destroy(&*self.device, self.handle);
        }
    }
}

impl<K: Destroy, D: Deref<Target: GpuDevice>> Debug for Owned<K, D> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_tuple("Owned").field(&self.handle).finish()
    }
}
