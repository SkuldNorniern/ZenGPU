//! A ring of textures one process draws and another shows.
//!
//! Frame `n` is drawn into texture `(n - 1) % count`. The `drawn` timeline is at the newest
//! finished frame, `returned` at the last one the reader is done with, so neither side sends
//! messages or waits for a frame that may never come.

use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::Arc;

use zengpu_hal::{
    GpuDevice, GpuError, Owned, Result, SharedTexture, SharedTimeline, TextureDesc, TextureHandle,
    UsageError, marker,
};
use zengpu_shader::DeviceRef;

type Shared = Arc<dyn GpuDevice>;

/// The least that lets one side draw while the other shows.
const LEAST: usize = 2;

fn misuse(what: &str) -> GpuError {
    GpuError::InvalidUsage(UsageError::BindingMismatch(what.into()))
}

/// One frame of a [`SharedRing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct SharedFrame {
    /// On the device of the side that got the frame.
    pub texture: TextureHandle,
    /// The first is 1.
    pub number: u64,
}

/// What a [`SharedRingReader`] is opened from. Send each part as [`zengpu_hal::OsHandle`] tells,
/// the textures in this order.
#[derive(Debug)]
#[non_exhaustive]
pub struct SharedRingExport {
    pub textures: Vec<SharedTexture>,
    pub drawn: SharedTimeline,
    pub returned: SharedTimeline,
}

impl SharedRingExport {
    /// Puts the parts together again on the other side.
    pub fn new(
        textures: Vec<SharedTexture>,
        drawn: SharedTimeline,
        returned: SharedTimeline,
    ) -> Self {
        Self {
            textures,
            drawn,
            returned,
        }
    }
}

struct Ring {
    textures: Vec<Owned<marker::Texture, Shared>>,
    drawn: Owned<marker::SharedTimeline, Shared>,
    returned: Owned<marker::SharedTimeline, Shared>,
    device: Shared,
}

impl Ring {
    fn frame(&self, number: u64) -> SharedFrame {
        let at = (number - 1) % self.textures.len() as u64;
        SharedFrame {
            texture: *self.textures[at as usize],
            number,
        }
    }
}

/// Textures drawn here and shown by another process, the producer's side.
///
/// Open the device with [`Features::SHARED_IMAGES`](crate::Features::SHARED_IMAGES), and draw on
/// the main queue. Work on another queue has to be waited for there before [`Self::finish`].
///
/// ```no_run
/// # use zengpu::{Device, Format, Result, SharedRing, SharedRingExport, SharedRingReader};
/// # use zengpu::hal::{TextureDesc, TextureUsage};
/// # fn draw(_: zengpu::hal::TextureHandle) {}
/// # fn show(_: zengpu::hal::TextureHandle) {}
/// # fn send(_: SharedRingExport) {}
/// # fn receive() -> SharedRingExport { unimplemented!() }
/// # fn producer(device: &Device) -> Result<()> {
/// let desc = TextureDesc {
///     width: 1280,
///     height: 720,
///     format: Format::Rgba8Unorm,
///     usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
///     ..Default::default()
/// };
/// let mut ring = SharedRing::new(device, desc, 3)?;
/// send(ring.export()?);
/// // each frame
/// if let Some(frame) = ring.next()? {
///     draw(frame.texture);
///     ring.finish(frame)?;
/// }
/// # Ok(())
/// # }
/// # fn consumer(device: &Device) -> Result<()> {
///
/// // in the other process
/// let mut reader = SharedRingReader::open(device, receive())?;
/// // each frame
/// if let Some(frame) = reader.latest()? {
///     show(frame.texture);
/// }
/// # Ok(())
/// # }
/// ```
pub struct SharedRing {
    ring: Ring,
    /// The frame to finish next.
    number: u64,
    /// `next` gave it out already.
    open: bool,
}

impl SharedRing {
    /// `count` textures of `desc`, at least 2. With 3, one more frame can be drawn ahead.
    pub fn new(device: &impl DeviceRef, desc: TextureDesc, count: usize) -> Result<Self> {
        if count < LEAST {
            return Err(misuse("a shared ring needs 2 textures or more"));
        }
        let device = Arc::clone(device.shared());
        let textures = (0..count)
            .map(|_| {
                let texture = device.create_shared_texture(desc)?;
                Ok(Owned::new(Arc::clone(&device), texture))
            })
            .collect::<Result<_>>()?;
        let timeline = || {
            let timeline = device.create_shared_timeline()?;
            Ok::<_, GpuError>(Owned::new(Arc::clone(&device), timeline))
        };
        let (drawn, returned) = (timeline()?, timeline()?);
        Ok(Self {
            ring: Ring {
                textures,
                drawn,
                returned,
                device,
            },
            number: 1,
            open: false,
        })
    }

    /// Everything the one reader needs.
    pub fn export(&self) -> Result<SharedRingExport> {
        let Ring {
            textures,
            drawn,
            returned,
            device,
        } = &self.ring;
        Ok(SharedRingExport {
            textures: textures
                .iter()
                .map(|texture| device.export_texture(**texture))
                .collect::<Result<_>>()?,
            drawn: device.export_timeline(**drawn)?,
            returned: device.export_timeline(**returned)?,
        })
    }

    /// The frame to draw now, with whatever texels an older one left. `None` while the reader
    /// still has its texture: skip this frame. Never waits.
    ///
    /// `GpuError::PeerLost` once the reader's process is gone, where the OS tells. Make a new ring
    /// for the next one.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Result<Option<SharedFrame>> {
        let Ring {
            textures,
            returned,
            device,
            ..
        } = &self.ring;
        let frame = self.ring.frame(self.number);
        let back = device.shared_timeline_value(**returned)?;
        // the frame that last used the texture
        let older = self.number.saturating_sub(textures.len() as u64);
        if !self.open && older > 0 {
            if back < older {
                return Ok(None);
            }
            device.acquire_shared(frame.texture, **returned, older)?;
        }
        self.open = true;
        Ok(Some(frame))
    }

    /// Shows `frame` to the reader once the work on it is done.
    pub fn finish(&mut self, frame: SharedFrame) -> Result<()> {
        if !self.open || frame != self.ring.frame(self.number) {
            return Err(misuse("not the frame `next` gave last"));
        }
        let drawn = *self.ring.drawn;
        self.ring
            .device
            .release_shared(frame.texture, drawn, frame.number, &[])?;
        self.open = false;
        self.number += 1;
        Ok(())
    }
}

impl Debug for SharedRing {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("SharedRing")
            .field("textures", &self.ring.textures)
            .field("number", &self.number)
            .finish_non_exhaustive()
    }
}

/// The other side of a [`SharedRing`]. One ring has one reader.
pub struct SharedRingReader {
    ring: Ring,
    held: Option<SharedFrame>,
}

impl SharedRingReader {
    /// Opens the ring of another process, on the same GPU and driver. The driver believes what
    /// `export` says, so take it only from a process you trust.
    pub fn open(device: &impl DeviceRef, export: SharedRingExport) -> Result<Self> {
        if export.textures.len() < LEAST {
            return Err(misuse("a shared ring has 2 textures or more"));
        }
        let device = Arc::clone(device.shared());
        let textures = export
            .textures
            .into_iter()
            .map(|shared| {
                let texture = device.import_texture(shared)?;
                Ok(Owned::new(Arc::clone(&device), texture))
            })
            .collect::<Result<_>>()?;
        let timeline = |shared| {
            let timeline = device.import_timeline(shared)?;
            Ok::<_, GpuError>(Owned::new(Arc::clone(&device), timeline))
        };
        let (drawn, returned) = (timeline(export.drawn)?, timeline(export.returned)?);
        Ok(Self {
            ring: Ring {
                textures,
                drawn,
                returned,
                device,
            },
            held: None,
        })
    }

    /// The newest finished frame, the same as before when there is no newer one. `None` before
    /// the first. Never waits.
    ///
    /// The texture stays readable until this gives another one. By then, all work with it has to
    /// be on the main queue, or waited for there.
    ///
    /// `GpuError::PeerLost` once the producer's process is gone, where the OS tells.
    pub fn latest(&mut self) -> Result<Option<SharedFrame>> {
        let Ring {
            drawn,
            returned,
            device,
            ..
        } = &self.ring;
        let newest = device.shared_timeline_value(**drawn)?;
        if newest == self.held.map_or(0, |held| held.number) {
            return Ok(self.held);
        }
        // hands back everything before `newest` at once
        let done = newest - 1;
        if let Some(held) = self.held.take() {
            device.release_shared(held.texture, **returned, done, &[])?;
        } else if device.shared_timeline_value(**returned)? < done {
            // Frames went by before this reader looked. Only a texture can move the timeline, so
            // the last of them crosses over and back.
            let skipped = self.ring.frame(done);
            device.acquire_shared(skipped.texture, **drawn, done)?;
            device.release_shared(skipped.texture, **returned, done, &[])?;
        }
        let frame = self.ring.frame(newest);
        device.acquire_shared(frame.texture, **drawn, newest)?;
        self.held = Some(frame);
        Ok(self.held)
    }
}

impl Debug for SharedRingReader {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("SharedRingReader")
            .field("textures", &self.ring.textures)
            .field("held", &self.held)
            .finish_non_exhaustive()
    }
}

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::env;
    use std::time::Duration;

    use zengpu_hal::{TextureRead, TextureRegion, TextureUsage, TextureWrite};

    use super::*;
    use crate::shader::finish;
    use crate::{BackendPreference, Device, DeviceRequest, Features, Instance};

    const SIDE: u32 = 8;
    const COUNT: usize = 3;

    fn open() -> Option<Device> {
        let request = DeviceRequest {
            required: Features::SHARED_IMAGES,
            ..DeviceRequest::default()
        };
        let instance = Instance::builder()
            .validation(env::var_os("ZENGPU_VALIDATION").is_some())
            .backend(BackendPreference::Metal)
            .backend(BackendPreference::Vulkan)
            .build();
        instance
            .enumerate_adapters()
            .iter()
            .find_map(|adapter| adapter.open(request.clone()).ok())
    }

    fn pair() -> Option<(SharedRing, SharedRingReader)> {
        let (ours, theirs) = (open()?, open()?);
        let desc = TextureDesc {
            width: SIDE,
            height: SIDE,
            usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_SRC | TextureUsage::TRANSFER_DST,
            ..TextureDesc::default()
        };
        let ring = SharedRing::new(&ours, desc, COUNT).unwrap();
        let reader = SharedRingReader::open(&theirs, ring.export().unwrap()).unwrap();
        Some((ring, reader))
    }

    const fn whole() -> TextureRegion {
        TextureRegion::rect(0, 0, SIDE, SIDE)
    }

    /// Draws the next frame, every byte its number. False when the ring is full.
    fn draw(ring: &mut SharedRing) -> bool {
        let Some(frame) = ring.next().unwrap() else {
            return false;
        };
        let device = Arc::clone(&ring.ring.device);
        let write = TextureWrite {
            texture: frame.texture,
            region: whole(),
            data: &[frame.number as u8; (SIDE * SIDE * 4) as usize],
            bytes_per_row: SIDE * 4,
        };
        device.write_textures(&[write]).unwrap();
        ring.finish(frame).unwrap();
        // `latest` sees only what the gpu is done with
        finish(&*device).unwrap();
        true
    }

    /// The number of the newest frame, which its texels must say too.
    fn look(reader: &mut SharedRingReader) -> Option<u64> {
        let frame = reader.latest().unwrap()?;
        let device = &reader.ring.device;
        let read = device
            .read_textures(&[TextureRead::new(frame.texture, whole())])
            .unwrap();
        read.wait(Duration::from_secs(20)).unwrap();
        let texels = read.bytes(0).unwrap();
        assert!(texels.iter().all(|&byte| byte == frame.number as u8));
        finish(&**device).unwrap();
        Some(frame.number)
    }

    #[test]
    fn a_reader_always_gets_the_newest_frame() {
        let Some((mut ring, mut reader)) = pair() else {
            return;
        };
        assert_eq!(look(&mut reader), None);
        for number in 1..=8 {
            assert!(draw(&mut ring));
            assert_eq!(look(&mut reader), Some(number));
        }
        assert_eq!(look(&mut reader), Some(8), "kept while nothing is newer");
        // two are free beside the one it shows
        assert_eq!([(); 3].map(|()| draw(&mut ring)), [true, true, false]);
        assert_eq!(look(&mut reader), Some(10));
        assert_eq!([(); 3].map(|()| draw(&mut ring)), [true, true, false]);
        assert_eq!(look(&mut reader), Some(12));
    }

    #[test]
    fn a_late_reader_frees_the_frames_it_never_saw() {
        let Some((mut ring, mut reader)) = pair() else {
            return;
        };
        assert_eq!([(); 4].map(|()| draw(&mut ring)), [true, true, true, false]);
        assert_eq!(look(&mut reader), Some(3));
        assert_eq!([(); 3].map(|()| draw(&mut ring)), [true, true, false]);
        assert_eq!(look(&mut reader), Some(5));
    }

    #[test]
    fn only_the_open_frame_can_be_finished() {
        let Some((mut ring, _reader)) = pair() else {
            return;
        };
        let first = ring.next().unwrap().unwrap();
        assert_eq!(ring.next().unwrap(), Some(first), "not finished yet");
        ring.finish(first).unwrap();
        assert!(ring.finish(first).is_err());
        assert!(SharedRing::new(&ring.ring.device, TextureDesc::default(), 1).is_err());
    }
}
