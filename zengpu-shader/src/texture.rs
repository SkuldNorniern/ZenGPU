//! Pictures that free themselves.

use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::mem::{size_of_val, zeroed};
use std::ops::Deref;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use zengpu_hal::{
    Format, GpuError, Owned, Pod, Result, SamplerDesc, SamplerHandle, TextureDesc, TextureHandle,
    TextureRead, TextureRegion, TextureUsage, TextureWrite, as_bytes, as_bytes_mut, marker,
};

use crate::device::{DeviceRef, SharedDevice, finish, foreign, invalid, same};

/// How a kernel's `.sample(..)` reads a [`Texture`]. A clone is the same sampler. Devices hold
/// only a few thousand, so share one between textures.
#[derive(Clone)]
pub struct Sampler {
    handle: Arc<Owned<marker::Sampler, SharedDevice>>,
    device: SharedDevice,
}

impl Sampler {
    pub fn new(device: &impl DeviceRef, desc: SamplerDesc) -> Result<Self> {
        let device = Arc::clone(device.shared());
        let handle = Owned::new(Arc::clone(&device), device.create_sampler(desc)?);
        Ok(Self {
            handle: Arc::new(handle),
            device,
        })
    }

    /// For the raw HAL. The sampler stays owned here.
    pub fn handle(&self) -> SamplerHandle {
        **self.handle
    }
}

impl Debug for Sampler {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_tuple("Sampler").field(&self.handle()).finish()
    }
}

/// A 2D picture kernels read, for a param `texture`. Freed on drop, once the GPU is done with it.
///
/// `.sample(..)` filters linearly where the format can and clamps to the edge;
/// [`Self::with_sampler`] changes that. A picture kernels write is an [`Image`].
///
/// Texels are any plain type that adds up to the format's rows, as `[u8; 4]` or `u32` for
/// `Rgba8Unorm`.
pub struct Texture {
    handle: Owned<marker::Texture, SharedDevice>,
    /// Kept while the texture points at it.
    sampler: Option<Sampler>,
    device: SharedDevice,
    size: [u32; 2],
    format: Format,
    /// A kernel took it, so its sampler may be in use.
    bound: AtomicBool,
}

impl Texture {
    /// A `[width, height]` picture of `texels`, top row first.
    pub fn from_slice<T: Pod>(
        device: &impl DeviceRef,
        size: [usize; 2],
        format: Format,
        texels: &[T],
    ) -> Result<Self> {
        let texture = Self::make(device, size, format, TextureUsage::empty())?;
        texture.write(texels)?;
        Ok(texture)
    }

    fn make(
        device: &impl DeviceRef,
        size: [usize; 2],
        format: Format,
        usage: TextureUsage,
    ) -> Result<Self> {
        let device = Arc::clone(device.shared());
        let size = match size.map(u32::try_from) {
            [Ok(width), Ok(height)] if width > 0 && height > 0 => [width, height],
            _ => return Err(invalid(format!("no picture can be {size:?}"))),
        };
        if !device.format_caps(format).sampled {
            return Err(GpuError::Unsupported(format!(
                "{format:?} textures on {:?}",
                device.backend()
            )));
        }
        let handle = device.create_texture(TextureDesc {
            width: size[0],
            height: size[1],
            format,
            usage: usage
                | TextureUsage::SAMPLED
                | TextureUsage::TRANSFER_SRC
                | TextureUsage::TRANSFER_DST,
            ..TextureDesc::default()
        })?;
        let handle = Owned::new(Arc::clone(&device), handle);
        device.set_sampler(*handle, None)?;
        Ok(Self {
            handle,
            sampler: None,
            device,
            size,
            format,
            bound: AtomicBool::new(false),
        })
    }

    /// The same picture read through `sampler`. Waits for the GPU if a kernel already took it.
    pub fn with_sampler(mut self, sampler: &Sampler) -> Result<Self> {
        if !same(&sampler.device, &self.device) {
            return Err(foreign("sampler"));
        }
        if *self.bound.get_mut() {
            finish(&*self.device)?;
            *self.bound.get_mut() = false;
        }
        self.device
            .set_sampler(*self.handle, Some(sampler.handle()))?;
        self.sampler = Some(sampler.clone());
        Ok(self)
    }

    /// Replaces all texels, after the kernels that use them.
    pub fn write<T: Pod>(&self, texels: &[T]) -> Result<()> {
        self.write_at([0, 0], self.size(), texels)
    }

    /// Replaces the texels of one rectangle, `size` from its top left corner `at`.
    pub fn write_at<T: Pod>(&self, at: [usize; 2], size: [usize; 2], texels: &[T]) -> Result<()> {
        let region = self.region(at, size)?;
        let need = self.bytes(region);
        if size_of_val(texels) as u64 != need {
            return Err(invalid(format!(
                "{} bytes for {size:?} texels of {:?}, which take {need}",
                size_of_val(texels),
                self.format
            )));
        }
        // it copies the texels out and does not wait
        self.device
            .write_textures(&[TextureWrite {
                texture: *self.handle,
                region,
                data: as_bytes(texels),
                bytes_per_row: self.format.row_bytes(region.width) as u32,
            }])
            .map(drop)
    }

    /// All texels, top row first, once the kernels that write them are done.
    pub fn read<T: Pod>(&self) -> Result<Vec<T>> {
        self.read_at([0, 0], self.size())
    }

    /// The texels of one rectangle, `size` from its top left corner `at`.
    pub fn read_at<T: Pod>(&self, at: [usize; 2], size: [usize; 2]) -> Result<Vec<T>> {
        let region = self.region(at, size)?;
        let need = self.bytes(region);
        let each = size_of::<T>() as u64;
        if each == 0 || !need.is_multiple_of(each) {
            return Err(invalid(format!(
                "{need} bytes of {:?} texels as values of {each}",
                self.format
            )));
        }
        // SAFETY: any bytes, zeros too, are a valid `T: Pod`.
        let mut texels = vec![unsafe { zeroed() }; (need / each) as usize];
        let read = self
            .device
            .read_textures(&[TextureRead::new(*self.handle, region)])?;
        read.wait(Duration::MAX)?;
        read.read_into(0, as_bytes_mut(&mut texels))?;
        Ok(texels)
    }

    /// `[width, height]`, which is also what `run` takes for one thread per texel.
    pub fn size(&self) -> [usize; 2] {
        self.size.map(|side| side as usize)
    }

    pub fn format(&self) -> Format {
        self.format
    }

    /// For the raw HAL. The texture stays owned here.
    pub fn handle(&self) -> TextureHandle {
        *self.handle
    }

    /// Its slot for a kernel of `device`, where it is bound to `param`.
    #[doc(hidden)]
    #[inline]
    pub fn slot(&self, device: &SharedDevice, param: &str) -> Result<u32> {
        if !same(&self.device, device) {
            return Err(foreign(param));
        }
        self.bound.store(true, Ordering::Relaxed);
        Ok(self.handle.index())
    }

    fn region(&self, at: [usize; 2], size: [usize; 2]) -> Result<TextureRegion> {
        let fits = |axis: usize| {
            let end = at[axis].checked_add(size[axis]);
            size[axis] > 0 && end.is_some_and(|end| end <= self.size[axis] as usize)
        };
        if !fits(0) || !fits(1) {
            return Err(invalid(format!(
                "{size:?} texels at {at:?} of a picture of {:?}",
                self.size
            )));
        }
        // in bounds, so each fits a `u32`
        let ([x, y], [width, height]) = (at.map(|v| v as u32), size.map(|v| v as u32));
        Ok(TextureRegion::rect(x, y, width, height))
    }

    fn bytes(&self, region: TextureRegion) -> u64 {
        self.format.row_bytes(region.width) * u64::from(self.format.block_rows(region.height))
    }
}

impl Debug for Texture {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("Texture")
            .field("handle", &*self.handle)
            .field("size", &self.size)
            .field("format", &self.format)
            .finish()
    }
}

/// A [`Texture`] kernels also write, for a param `image`. It goes to a param `texture` as well.
///
/// Drivers keep a picture only read in a faster form, so take `Texture` where nothing stores to
/// it.
#[derive(Debug)]
pub struct Image(Texture);

impl Image {
    /// A `[width, height]` picture. Its texels are unspecified until written.
    pub fn new(device: &impl DeviceRef, size: [usize; 2], format: Format) -> Result<Self> {
        let shared = device.shared();
        if !shared.format_caps(format).storage {
            return Err(GpuError::Unsupported(format!(
                "kernels that write {format:?} on {:?}",
                shared.backend()
            )));
        }
        Texture::make(device, size, format, TextureUsage::STORAGE).map(Self)
    }

    /// A picture of `texels`, top row first.
    pub fn from_slice<T: Pod>(
        device: &impl DeviceRef,
        size: [usize; 2],
        format: Format,
        texels: &[T],
    ) -> Result<Self> {
        let image = Self::new(device, size, format)?;
        image.write(texels)?;
        Ok(image)
    }

    /// See [`Texture::with_sampler`].
    pub fn with_sampler(self, sampler: &Sampler) -> Result<Self> {
        self.0.with_sampler(sampler).map(Self)
    }
}

impl Deref for Image {
    type Target = Texture;

    fn deref(&self) -> &Texture {
        &self.0
    }
}
