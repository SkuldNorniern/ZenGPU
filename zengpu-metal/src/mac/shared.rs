//! Textures and timelines other processes open, by handles that go over an `NSXPCConnection`.

use std::ffi::c_void;
use std::ptr::NonNull;

use metal::foreign_types::ForeignType;
use metal::{DeviceRef, MTLSharedEvent, MTLTexture, SharedEvent, Texture};
use objc::runtime::{BOOL, Class, NO, Object};
use objc::{msg_send, sel, sel_impl};
use zengpu_hal::{
    Features, GpuError, GpuId, OsHandle, Point, Result, SharedTexture, SharedTextureInfo,
    SharedTimeline, SharedTimelineHandle, TextureDesc, TextureHandle, UsageError, XpcObject,
};

use super::convert;
use super::device::{MetalDevice, MetalTexture, lock, stale};

/// The shared side of a texture.
#[derive(Clone, Copy)]
pub(crate) struct Crossing {
    /// Made here, so it can be exported.
    ours: bool,
    /// The other side has it.
    away: bool,
}

/// An event two devices use.
pub(crate) struct SharedLine {
    event: SharedEvent,
    ours: bool,
    /// The last value signaled from here.
    last: u64,
}

/// A handle object, released on drop.
struct Retained(NonNull<Object>);

// SAFETY: the handles are immutable, and any thread may release an object.
unsafe impl Send for Retained {}
unsafe impl Sync for Retained {}

impl Drop for Retained {
    fn drop(&mut self) {
        // SAFETY: gives back the reference this was made with.
        let () = unsafe { msg_send![self.0.as_ptr(), release] };
    }
}

fn misuse(what: &str) -> GpuError {
    GpuError::InvalidUsage(UsageError::BindingMismatch(what.into()))
}

/// A handle to send, from a `new...Handle` call. Takes over its reference.
fn handle(object: *mut Object) -> Result<OsHandle> {
    let object =
        NonNull::new(object).ok_or_else(|| GpuError::Backend("metal: no shared handle".into()))?;
    let raw: NonNull<c_void> = object.cast();
    // SAFETY: the box holds the reference that keeps the object alive.
    let object = unsafe { XpcObject::new(raw, Box::new(Retained(object))) };
    Ok(OsHandle::Object(object))
}

/// The object of a handle, which must be a `class`: Metal raises on any other.
fn object(handle: &OsHandle, class: &str) -> Result<*mut Object> {
    let OsHandle::Object(object) = handle else {
        return Err(misuse("not an XPC handle"));
    };
    let object: *mut Object = object.as_ptr().cast();
    let class = Class::get(class).ok_or(GpuError::UnsupportedFeatures(Features::SHARED_IMAGES))?;
    // SAFETY: `XpcObject` holds a live object.
    let fits: BOOL = unsafe { msg_send![object, isKindOfClass: class] };
    if fits == NO {
        return Err(misuse("the handle is of something else"));
    }
    Ok(object)
}

/// Whether Metal has shared textures here: macOS 10.14, iOS 13.
pub(super) fn supported(device: &DeviceRef) -> bool {
    // SAFETY: every Metal device is an NSObject.
    let has: BOOL =
        unsafe { msg_send![device, respondsToSelector: sel!(newSharedTextureWithDescriptor:)] };
    has != NO
}

impl MetalDevice {
    fn check_sharing(&self) -> Result<()> {
        if self.inner.sharing {
            Ok(())
        } else {
            Err(GpuError::UnsupportedFeatures(Features::SHARED_IMAGES))
        }
    }

    fn gpu_id(&self) -> GpuId {
        let mut id = [0; 32];
        id[..4].copy_from_slice(b"MTL\0");
        id[8..16].copy_from_slice(&self.inner.device.registry_id().to_le_bytes());
        GpuId(id)
    }

    /// `raw`: a texture with a reference to take over, or null.
    fn insert_shared(
        &self,
        raw: *mut MTLTexture,
        desc: TextureDesc,
        ours: bool,
    ) -> Result<TextureHandle> {
        if raw.is_null() {
            return Err(GpuError::Backend("metal: no shared texture".into()));
        }
        // SAFETY: not null, and the caller hands over its reference.
        let tex = unsafe { Texture::from_ptr(raw) };
        let alike = tex.width() == u64::from(desc.width)
            && tex.height() == u64::from(desc.height)
            && tex.pixel_format() == convert::pixel_format(desc.format);
        if !alike {
            return Err(misuse("the shared texture is not what its info says"));
        }
        self.inner.reap_textures();
        Ok(lock(&self.inner.textures)?.insert(MetalTexture {
            tex,
            desc,
            level_slots: Vec::new(),
            crossing: Some(Crossing { ours, away: !ours }),
        }))
    }

    pub(super) fn create_shared_texture_impl(&self, desc: TextureDesc) -> Result<TextureHandle> {
        self.check_sharing()?;
        desc.check_shared()?;
        let td = self.texture_descriptor(&desc)?;
        // the only mode Metal shares
        td.set_storage_mode(metal::MTLStorageMode::Private);
        // SAFETY: a valid descriptor; the call returns a new reference or nil.
        let raw = unsafe { msg_send![&*self.inner.device, newSharedTextureWithDescriptor: &*td] };
        self.insert_shared(raw, desc, true)
    }

    pub(super) fn export_texture_impl(&self, texture: TextureHandle) -> Result<SharedTexture> {
        self.check_sharing()?;
        let textures = lock(&self.inner.textures)?;
        let entry = textures
            .get(texture)
            .ok_or_else(|| stale(texture, &textures))?;
        if !entry.crossing.is_some_and(|crossing| crossing.ours) {
            return Err(misuse(
                "only a texture from create_shared_texture can be exported",
            ));
        }
        // SAFETY: a shared texture; the call returns a new reference or nil.
        let object = unsafe { msg_send![&*entry.tex, newSharedTextureHandle] };
        Ok(SharedTexture {
            handle: handle(object)?,
            info: SharedTextureInfo::new(entry.desc, self.gpu_id(), [0; 2]),
        })
    }

    pub(super) fn import_texture_impl(&self, shared: SharedTexture) -> Result<TextureHandle> {
        self.check_sharing()?;
        self.gpu_id().check(shared.info.gpu())?;
        let desc = shared.info.desc();
        desc.check_shared()?;
        let object = object(&shared.handle, "MTLSharedTextureHandle")?;
        // SAFETY: a texture handle of this GPU; the call returns a new reference or nil.
        let raw = unsafe { msg_send![&*self.inner.device, newSharedTextureWithHandle: object] };
        self.insert_shared(raw, desc, false)
    }

    /// `raw`: an event with a reference to take over, or null.
    fn insert_line(&self, raw: *mut MTLSharedEvent, ours: bool) -> Result<SharedTimelineHandle> {
        if raw.is_null() {
            return Err(GpuError::Backend("metal: no shared event".into()));
        }
        // SAFETY: not null, and the caller hands over its reference.
        let event = unsafe { SharedEvent::from_ptr(raw) };
        let line = SharedLine {
            event,
            ours,
            last: 0,
        };
        Ok(lock(&self.inner.shared_lines)?.insert(line))
    }

    pub(super) fn create_shared_timeline_impl(&self) -> Result<SharedTimelineHandle> {
        self.check_sharing()?;
        // SAFETY: the call returns a new reference or nil.
        let raw = unsafe { msg_send![&*self.inner.device, newSharedEvent] };
        self.insert_line(raw, true)
    }

    pub(super) fn export_timeline_impl(
        &self,
        timeline: SharedTimelineHandle,
    ) -> Result<SharedTimeline> {
        self.check_sharing()?;
        let lines = lock(&self.inner.shared_lines)?;
        let line = lines.get(timeline).ok_or_else(|| stale(timeline, &lines))?;
        if !line.ours {
            return Err(misuse(
                "only a timeline from create_shared_timeline can be exported",
            ));
        }
        // SAFETY: a shared event; the call returns a new reference or nil.
        let object = unsafe { msg_send![&*line.event, newSharedEventHandle] };
        Ok(SharedTimeline {
            handle: handle(object)?,
            gpu: self.gpu_id(),
        })
    }

    pub(super) fn import_timeline_impl(
        &self,
        shared: SharedTimeline,
    ) -> Result<SharedTimelineHandle> {
        self.check_sharing()?;
        self.gpu_id().check(shared.gpu)?;
        let object = object(&shared.handle, "MTLSharedEventHandle")?;
        // SAFETY: an event handle; the call returns a new reference or nil.
        let raw = unsafe { msg_send![&*self.inner.device, newSharedEventWithHandle: object] };
        self.insert_line(raw, false)
    }

    pub(super) fn shared_timeline_value_impl(&self, timeline: SharedTimelineHandle) -> Result<u64> {
        let lines = lock(&self.inner.shared_lines)?;
        let line = lines.get(timeline).ok_or_else(|| stale(timeline, &lines))?;
        Ok(line.event.signaled_value())
    }

    /// Hands `texture` over at `value` of `timeline`: `away` gives, else takes. The queue signals
    /// after everything before, and holds back everything after a wait.
    pub(super) fn hand_over(
        &self,
        texture: TextureHandle,
        timeline: SharedTimelineHandle,
        value: u64,
        waits: &[Point],
        away: bool,
    ) -> Result<Point> {
        self.check_sharing()?;
        let mut textures = lock(&self.inner.textures)?;
        if textures.get(texture).is_none() {
            return Err(stale(texture, &textures));
        }
        let Some(crossing) = textures
            .get_mut(texture)
            .and_then(|entry| entry.crossing.as_mut())
        else {
            return Err(misuse("the texture is not shared"));
        };
        if crossing.away == away {
            return Err(misuse(if away {
                "release_shared of a texture the other side has"
            } else {
                "acquire_shared of a texture this device has"
            }));
        }
        let mut lines = lock(&self.inner.shared_lines)?;
        if lines.get(timeline).is_none() {
            return Err(stale(timeline, &lines));
        }
        let Some(line) = lines.get_mut(timeline) else {
            return Err(GpuError::DeviceLost);
        };
        let last = line.last.max(line.event.signaled_value());
        if value == u64::MAX || (away && value <= last) {
            return Err(misuse(&format!(
                "value {value} on a shared timeline at {last}"
            )));
        }
        let cmd = self.inner.command_buffer();
        if away {
            cmd.encode_signal_event(&line.event, value);
        } else {
            cmd.encode_wait_for_event(&line.event, value);
        }
        let (point, _) = self.inner.submissions.start(vec![cmd], Vec::new(), waits)?;
        if away {
            line.last = value;
        }
        crossing.away = away;
        Ok(point)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use zengpu_hal::{
        DeviceRequest, GpuDevice, TextureRead, TextureRegion, TextureUsage, TextureWrite,
    };

    use super::*;
    use crate::MetalInstance;

    const SIDE: u32 = 16;

    fn open() -> Option<MetalDevice> {
        let adapter = MetalInstance::new().request_metal_adapter()?;
        let asked = DeviceRequest {
            required: Features::SHARED_IMAGES,
            ..DeviceRequest::default()
        };
        adapter.open_metal(asked).ok()
    }

    fn desc() -> TextureDesc {
        TextureDesc {
            width: SIDE,
            height: SIDE,
            usage: TextureUsage::SAMPLED | TextureUsage::TRANSFER_SRC | TextureUsage::TRANSFER_DST,
            ..TextureDesc::default()
        }
    }

    const fn whole() -> TextureRegion {
        TextureRegion::rect(0, 0, SIDE, SIDE)
    }

    fn fill(device: &MetalDevice, texture: TextureHandle, byte: u8) {
        let write = TextureWrite {
            texture,
            region: whole(),
            data: &[byte; (SIDE * SIDE * 4) as usize],
            bytes_per_row: SIDE * 4,
        };
        device.write_textures(&[write]).unwrap();
    }

    fn holds(device: &MetalDevice, texture: TextureHandle, byte: u8) -> bool {
        let read = device
            .read_textures(&[TextureRead::new(texture, whole())])
            .unwrap();
        read.wait(Duration::from_secs(20)).unwrap();
        read.bytes(0).unwrap().iter().all(|&found| found == byte)
    }

    #[test]
    fn a_texture_goes_to_another_device_and_back() {
        let (Some(ours), Some(theirs)) = (open(), open()) else {
            return;
        };
        let texture = ours.create_shared_texture(desc()).unwrap();
        let line = ours.create_shared_timeline().unwrap();
        let far = theirs
            .import_texture(ours.export_texture(texture).unwrap())
            .unwrap();
        let far_line = theirs
            .import_timeline(ours.export_timeline(line).unwrap())
            .unwrap();
        let refused = |result: Result<Point>| matches!(result, Err(GpuError::InvalidUsage(_)));
        assert!(refused(ours.acquire_shared(texture, line, 1)), "has it");
        assert!(refused(ours.release_shared(texture, line, 0, &[])));
        for round in 0..3 {
            let value = u64::from(round) * 2 + 1;
            fill(&ours, texture, round + 1);
            ours.release_shared(texture, line, value, &[]).unwrap();
            theirs.acquire_shared(far, far_line, value).unwrap();
            assert!(holds(&theirs, far, round + 1));
            fill(&theirs, far, round + 100);
            theirs
                .release_shared(far, far_line, value + 1, &[])
                .unwrap();
            ours.acquire_shared(texture, line, value + 1).unwrap();
            assert!(holds(&ours, texture, round + 100));
        }
    }

    #[test]
    fn a_handle_of_something_else_is_refused() {
        let Some(device) = open() else {
            return;
        };
        let line = device.create_shared_timeline().unwrap();
        let texture = device.create_shared_texture(desc()).unwrap();
        let swapped = SharedTexture {
            handle: device.export_timeline(line).unwrap().handle,
            info: device.export_texture(texture).unwrap().info,
        };
        assert!(matches!(
            device.import_texture(swapped),
            Err(GpuError::InvalidUsage(_))
        ));
    }
}
