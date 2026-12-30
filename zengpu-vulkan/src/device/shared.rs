//! Textures and timelines other processes open. The texture crosses in `GENERAL`, through a
//! transfer to and from the external queue family.

use zengpu_hal::{GpuId, SharedTexture, SharedTextureInfo, SharedTimeline, SharedTimelineHandle};

use self::os::Calls;
use super::memory::{Allocation, Need, for_one_image};
use super::transfer::stale_texture;
use super::*;

/// What a device that can share knows.
pub(crate) struct Sharing {
    calls: Calls,
    gpu: GpuId,
    /// Every family that may use an image, the same for all devices of this GPU: both sides must
    /// make the image alike.
    families: Vec<u32>,
}

impl Sharing {
    pub(super) const EXTENSIONS: [&CStr; 2] = os::EXTENSIONS;

    /// Whether timelines can cross here. For images it depends on the format.
    pub(super) fn supported(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
        use vk::ExternalSemaphoreFeatureFlags as Can;
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let asked = vk::PhysicalDeviceExternalSemaphoreInfo::default()
            .handle_type(os::SEMAPHORE)
            .push_next(&mut kind);
        let mut found = vk::ExternalSemaphoreProperties::default();
        unsafe {
            instance.get_physical_device_external_semaphore_properties(physical, &asked, &mut found)
        };
        found
            .external_semaphore_features
            .contains(Can::EXPORTABLE | Can::IMPORTABLE)
    }

    pub(super) fn new(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        device: &Device,
    ) -> Self {
        let mut ids = vk::PhysicalDeviceIDProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut ids);
        unsafe { instance.get_physical_device_properties2(physical, &mut props) };
        let mut gpu = [0; 32];
        gpu[..16].copy_from_slice(&ids.device_uuid);
        gpu[16..].copy_from_slice(&ids.driver_uuid);
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let runs = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
        Self {
            calls: Calls::new(instance, device),
            gpu: GpuId(gpu),
            families: (0..)
                .zip(&families)
                .filter(|(_, family)| family.queue_flags.intersects(runs))
                .map(|(i, _)| i)
                .collect(),
        }
    }
}

/// Where the image of a new texture comes from.
pub(super) enum Origin<'a> {
    Own,
    /// Ours, for others to open.
    Shared(&'a Sharing),
    /// Of another device.
    Theirs(&'a Sharing, SharedTexture),
}

impl Origin<'_> {
    pub(super) fn sharing(&self) -> Option<&Sharing> {
        match self {
            Self::Own => None,
            Self::Shared(sharing) | Self::Theirs(sharing, _) => Some(sharing),
        }
    }
}

/// The shared side of a [`VulkanTexture`].
pub(crate) struct Crossing {
    info: SharedTextureInfo,
    /// Made here, so its memory can be exported.
    ours: bool,
    /// The other side has it.
    away: bool,
}

/// A timeline semaphore two devices use.
pub(crate) struct SharedSemaphore {
    pub(super) semaphore: vk::Semaphore,
    ours: bool,
    /// The last value signaled from here.
    last: u64,
}

fn misuse(what: &str) -> GpuError {
    GpuError::InvalidUsage(UsageError::BindingMismatch(what.into()))
}

/// Moves `part` between its resting layout and the other side.
fn cross(dev: &Device, cmd: vk::CommandBuffer, part: Part, family: u32, away: bool) {
    use vk::{AccessFlags as Access, ImageLayout as Layout};
    let any = Access::MEMORY_READ | Access::MEMORY_WRITE;
    let record = |barrier| {
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        // SAFETY: `cmd` is recording on `dev`, outside a pass.
        unsafe { barrier::submit(dev, cmd, all, all, &[], &[], &[barrier]) };
    };
    // both sides have to name the same layouts, so the move to and from rest is apart
    let moves = part.rest != Layout::GENERAL;
    let mut external = barrier::image(
        part.image,
        part.range,
        (Layout::GENERAL, Layout::GENERAL),
        Access::empty(),
        Access::empty(),
    );
    if away {
        if moves {
            let layouts = (part.rest, Layout::GENERAL);
            record(barrier::image(part.image, part.range, layouts, any, any));
        }
        external.src_access_mask = any;
        external.src_queue_family_index = family;
        external.dst_queue_family_index = vk::QUEUE_FAMILY_EXTERNAL;
        record(external);
    } else {
        external.dst_access_mask = any;
        external.src_queue_family_index = vk::QUEUE_FAMILY_EXTERNAL;
        external.dst_queue_family_index = family;
        record(external);
        if moves {
            let layouts = (Layout::GENERAL, part.rest);
            record(barrier::image(part.image, part.range, layouts, any, any));
        }
    }
}

impl VulkanDevice {
    fn sharing(&self) -> Result<&Sharing> {
        let sharing = self.inner.sharing.as_ref();
        sharing.ok_or(GpuError::UnsupportedFeatures(Features::SHARED_IMAGES))
    }

    /// Fails for a texture that cannot cross on this GPU.
    fn check_crossing(&self, desc: &TextureDesc, info: &vk::ImageCreateInfo<'_>) -> Result<()> {
        use vk::ExternalMemoryFeatureFlags as Can;
        let mut external =
            vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(os::MEMORY);
        let asked = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(info.format)
            .ty(info.image_type)
            .tiling(info.tiling)
            .usage(info.usage)
            .push_next(&mut external);
        let mut found = vk::ExternalImageFormatProperties::default();
        let mut props = vk::ImageFormatProperties2::default().push_next(&mut found);
        let supported = unsafe {
            self.inner
                .shared
                .instance
                .get_physical_device_image_format_properties2(
                    self.inner.physical,
                    &asked,
                    &mut props,
                )
        };
        let can = found.external_memory_properties.external_memory_features;
        if supported.is_err() || !can.contains(Can::EXPORTABLE | Can::IMPORTABLE) {
            return Err(GpuError::Unsupported(format!(
                "sharing {:?} textures with {:?} on this device",
                desc.format, desc.usage
            )));
        }
        Ok(())
    }

    /// The image of a shared texture and its memory. `info` says the rest of it.
    pub(super) fn make_shared_image(
        &self,
        desc: TextureDesc,
        info: vk::ImageCreateInfo<'_>,
        origin: Origin<'_>,
    ) -> Result<(vk::Image, Allocation, Option<Box<Crossing>>)> {
        let Some(sharing) = origin.sharing() else {
            return Err(misuse("not a shared texture"));
        };
        self.check_crossing(&desc, &info)?;
        let device = &self.inner.device;
        let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(os::MEMORY);
        let mut info = info.push_next(&mut external);
        if sharing.families.len() > 1 {
            info = info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&sharing.families);
        }
        let gpu = sharing.gpu;
        let image = unsafe { device.create_image(&info, None) }
            .map_err(|e| map_vk_err("vkCreateImage", e))?;
        let need = Need::image(device, image).memory;
        let made = match origin {
            Origin::Own => Err(misuse("not a shared texture")),
            Origin::Shared(_) => self
                .find_memory_type(need.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .ok_or(GpuError::OutOfMemory(MemoryUsage::GpuOnly))
                .and_then(|kind| {
                    let mut export =
                        vk::ExportMemoryAllocateInfo::default().handle_types(os::MEMORY);
                    let memory = for_one_image(device, kind, need.size, image, &mut export)
                        .map_err(|e| map_vk_err("vkAllocateMemory", e))?;
                    Ok((memory, true, [need.size, u64::from(kind)]))
                }),
            Origin::Theirs(_, shared) => {
                let native @ [size, kind] = shared.info.native();
                let fits = size >= need.size
                    && kind < 32
                    && need.memory_type_bits & (1u32 << (kind & 31)) != 0;
                if fits {
                    os::import_memory(device, kind as u32, size, image, shared.handle)
                        .map(|memory| (memory, false, native))
                } else {
                    Err(misuse("the shared texture is not what its info says"))
                }
            }
        };
        let bound = made.and_then(|(memory, ours, native)| {
            unsafe { device.bind_image_memory(image, memory.memory(), memory.offset()) }
                .map_err(|e| map_vk_err("vkBindImageMemory", e))?;
            let crossing = Crossing {
                info: SharedTextureInfo::new(desc, gpu, native),
                ours,
                away: !ours,
            };
            Ok((image, memory, Some(Box::new(crossing))))
        });
        if bound.is_err() {
            unsafe { device.destroy_image(image, None) };
        }
        bound
    }

    pub(super) fn create_shared_texture_impl(&self, desc: TextureDesc) -> Result<TextureHandle> {
        let sharing = self.sharing()?;
        let flat = desc.dimension == TexDim::D2
            && [desc.depth, desc.samples, desc.mip_levels, desc.array_layers] == [1; 4];
        if !flat {
            return Err(misuse(
                "a shared texture is 2D with one sample, one level and one layer",
            ));
        }
        self.make_texture(desc, Origin::Shared(sharing))
    }

    pub(super) fn export_texture_impl(&self, texture: TextureHandle) -> Result<SharedTexture> {
        let sharing = self.sharing()?;
        let textures = self.textures.lock().unwrap();
        let tex = textures.get(texture).ok_or_else(stale_texture)?;
        let Some(crossing) = tex.crossing.as_ref().filter(|crossing| crossing.ours) else {
            return Err(misuse(
                "only a texture from create_shared_texture can be exported",
            ));
        };
        Ok(SharedTexture {
            handle: sharing.calls.export_memory(tex._allocation.memory())?,
            info: crossing.info,
        })
    }

    pub(super) fn import_texture_impl(&self, shared: SharedTexture) -> Result<TextureHandle> {
        let sharing = self.sharing()?;
        sharing.gpu.check(shared.info.gpu())?;
        self.make_texture(shared.info.desc(), Origin::Theirs(sharing, shared))
    }

    fn make_semaphore(&self, ours: bool) -> Result<SharedSemaphore> {
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(os::SEMAPHORE);
        let mut info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        if ours {
            info = info.push_next(&mut export);
        }
        let semaphore = unsafe { self.inner.device.create_semaphore(&info, None) }
            .map_err(|e| map_vk_err("vkCreateSemaphore", e))?;
        Ok(SharedSemaphore {
            semaphore,
            ours,
            last: 0,
        })
    }

    pub(super) fn create_shared_timeline_impl(&self) -> Result<SharedTimelineHandle> {
        self.sharing()?;
        self.collect_garbage();
        let made = self.make_semaphore(true)?;
        Ok(self.shared_timelines.lock().unwrap().insert(made))
    }

    pub(super) fn export_timeline_impl(
        &self,
        timeline: SharedTimelineHandle,
    ) -> Result<SharedTimeline> {
        let sharing = self.sharing()?;
        let timelines = self.shared_timelines.lock().unwrap();
        let line = timelines
            .get(timeline)
            .ok_or_else(|| stale(timeline, &timelines))?;
        if !line.ours {
            return Err(misuse(
                "only a timeline from create_shared_timeline can be exported",
            ));
        }
        Ok(SharedTimeline {
            handle: sharing.calls.export_semaphore(line.semaphore)?,
            gpu: sharing.gpu,
        })
    }

    pub(super) fn import_timeline_impl(
        &self,
        shared: SharedTimeline,
    ) -> Result<SharedTimelineHandle> {
        let sharing = self.sharing()?;
        sharing.gpu.check(shared.gpu)?;
        self.collect_garbage();
        let made = self.make_semaphore(false)?;
        let opened = sharing
            .calls
            .import_semaphore(made.semaphore, shared.handle);
        if let Err(e) = opened {
            unsafe { self.inner.device.destroy_semaphore(made.semaphore, None) };
            return Err(e);
        }
        Ok(self.shared_timelines.lock().unwrap().insert(made))
    }

    pub(super) fn destroy_shared_timeline_impl(&self, timeline: SharedTimelineHandle) {
        let removed = self.shared_timelines.lock().unwrap().remove(timeline);
        if let Some(line) = removed {
            let mut lifetime = self.queues.lifetime.lock().unwrap();
            let gone = DeferredVulkanResource::Semaphore(line.semaphore);
            lifetime.deferred.push((self.queues.submitted(), gone));
        }
    }

    /// Where the GPU is on `line`. A driver sets the counter to its end when the other process
    /// dies.
    fn crossed(&self, line: &SharedSemaphore) -> Result<u64> {
        let device = &self.inner.device;
        match unsafe { device.get_semaphore_counter_value(line.semaphore) } {
            Ok(u64::MAX) if self.inner.is_lost() => Err(GpuError::DeviceLost),
            Ok(u64::MAX) => Err(GpuError::PeerLost),
            Ok(value) => Ok(value),
            Err(e) => Err(map_vk_err("vkGetSemaphoreCounterValue", e)),
        }
    }

    pub(super) fn shared_timeline_value_impl(&self, timeline: SharedTimelineHandle) -> Result<u64> {
        let timelines = self.shared_timelines.lock().unwrap();
        let line = timelines
            .get(timeline)
            .ok_or_else(|| stale(timeline, &timelines))?;
        self.crossed(line)
    }

    /// Hands `texture` over at `value` of `timeline`: `away` gives, else takes.
    pub(super) fn hand_over(
        &self,
        texture: TextureHandle,
        timeline: SharedTimelineHandle,
        value: u64,
        waits: &[Point],
        away: bool,
    ) -> Result<Point> {
        let sharing = self.sharing()?;
        if away {
            self.flush_queued_writes()?;
        }
        let mut textures = self.textures.lock().unwrap();
        let tex = textures.get_mut(texture).ok_or_else(stale_texture)?;
        let part = tex.part(0..1, 0..1);
        let Some(crossing) = &mut tex.crossing else {
            return Err(misuse("the texture is not shared"));
        };
        if crossing.away == away {
            return Err(misuse(if away {
                "release_shared of a texture the other side has"
            } else {
                "acquire_shared of a texture this device has"
            }));
        }
        let mut timelines = self.shared_timelines.lock().unwrap();
        if timelines.get(timeline).is_none() {
            return Err(stale(timeline, &timelines));
        }
        let Some(line) = timelines.get_mut(timeline) else {
            return Err(GpuError::DeviceLost);
        };
        let reached = self.crossed(line)?;
        // the end of the counter is how a dead peer looks
        if value == u64::MAX || (away && value <= line.last.max(reached)) {
            let last = line.last.max(reached);
            return Err(misuse(&format!(
                "value {value} on a shared timeline at {last}"
            )));
        }
        // an image all families share has no owner among them
        let family = if sharing.families.len() > 1 {
            vk::QUEUE_FAMILY_IGNORED
        } else {
            self.inner.queue_family
        };
        let cmd = self.queues.record(Lane::Main, |dev, cmd| {
            cross(dev, cmd, part, family, away);
            Ok(())
        })?;
        let at = (line.semaphore, value);
        let handoff = if away {
            Handoff {
                wait: None,
                signal: Some(at),
            }
        } else {
            Handoff {
                wait: Some((at, vk::PipelineStageFlags::ALL_COMMANDS)),
                signal: None,
            }
        };
        let point = self.queues.submit(Lane::Main, cmd, waits, Some(handoff))?;
        if away {
            line.last = value;
        }
        crossing.away = away;
        Ok(point)
    }
}

/// NT handles.
#[cfg(windows)]
mod os {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};

    use zengpu_hal::OsHandle;

    use super::*;

    pub(super) const EXTENSIONS: [&CStr; 2] = [
        khr::external_memory_win32::NAME,
        khr::external_semaphore_win32::NAME,
    ];
    pub(super) const MEMORY: vk::ExternalMemoryHandleTypeFlags =
        vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32;
    pub(super) const SEMAPHORE: vk::ExternalSemaphoreHandleTypeFlags =
        vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32;

    pub(super) struct Calls {
        memory: khr::external_memory_win32::Device,
        semaphore: khr::external_semaphore_win32::Device,
    }

    impl Calls {
        pub(super) fn new(instance: &ash::Instance, device: &Device) -> Self {
            Self {
                memory: khr::external_memory_win32::Device::new(instance, device),
                semaphore: khr::external_semaphore_win32::Device::new(instance, device),
            }
        }

        pub(super) fn export_memory(&self, memory: vk::DeviceMemory) -> Result<OsHandle> {
            let info = vk::MemoryGetWin32HandleInfoKHR::default()
                .memory(memory)
                .handle_type(MEMORY);
            let handle = unsafe { self.memory.get_memory_win32_handle(&info) }
                .map_err(|e| map_vk_err("vkGetMemoryWin32HandleKHR", e))?;
            Ok(owned(handle))
        }

        pub(super) fn export_semaphore(&self, semaphore: vk::Semaphore) -> Result<OsHandle> {
            let info = vk::SemaphoreGetWin32HandleInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(SEMAPHORE);
            let handle = unsafe { self.semaphore.get_semaphore_win32_handle(&info) }
                .map_err(|e| map_vk_err("vkGetSemaphoreWin32HandleKHR", e))?;
            Ok(owned(handle))
        }

        /// The driver keeps a reference of its own, so the handle is closed after.
        pub(super) fn import_semaphore(
            &self,
            semaphore: vk::Semaphore,
            handle: OsHandle,
        ) -> Result<()> {
            let info = vk::ImportSemaphoreWin32HandleInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(SEMAPHORE)
                .handle(raw(&handle)?);
            unsafe { self.semaphore.import_semaphore_win32_handle(&info) }
                .map_err(|e| map_vk_err("vkImportSemaphoreWin32HandleKHR", e))
        }
    }

    fn owned(handle: vk::HANDLE) -> OsHandle {
        // SAFETY: the driver just made it for us
        OsHandle::Win32(unsafe { OwnedHandle::from_raw_handle(handle as RawHandle) })
    }

    fn raw(handle: &OsHandle) -> Result<vk::HANDLE> {
        match handle {
            OsHandle::Win32(handle) => Ok(handle.as_raw_handle() as vk::HANDLE),
            _ => Err(misuse("not a Win32 handle")),
        }
    }

    /// Closes the handle after, as with a semaphore.
    pub(super) fn import_memory(
        device: &Device,
        kind: u32,
        size: u64,
        image: vk::Image,
        handle: OsHandle,
    ) -> Result<Allocation> {
        let mut import = vk::ImportMemoryWin32HandleInfoKHR::default()
            .handle_type(MEMORY)
            .handle(raw(&handle)?);
        for_one_image(device, kind, size, image, &mut import)
            .map_err(|e| map_vk_err("vkAllocateMemory", e))
    }
}

/// File descriptors.
#[cfg(all(unix, not(target_vendor = "apple")))]
mod os {
    use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};

    use zengpu_hal::OsHandle;

    use super::*;

    pub(super) const EXTENSIONS: [&CStr; 2] = [
        khr::external_memory_fd::NAME,
        khr::external_semaphore_fd::NAME,
    ];
    pub(super) const MEMORY: vk::ExternalMemoryHandleTypeFlags =
        vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
    pub(super) const SEMAPHORE: vk::ExternalSemaphoreHandleTypeFlags =
        vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD;

    pub(super) struct Calls {
        memory: khr::external_memory_fd::Device,
        semaphore: khr::external_semaphore_fd::Device,
    }

    impl Calls {
        pub(super) fn new(instance: &ash::Instance, device: &Device) -> Self {
            Self {
                memory: khr::external_memory_fd::Device::new(instance, device),
                semaphore: khr::external_semaphore_fd::Device::new(instance, device),
            }
        }

        pub(super) fn export_memory(&self, memory: vk::DeviceMemory) -> Result<OsHandle> {
            let info = vk::MemoryGetFdInfoKHR::default()
                .memory(memory)
                .handle_type(MEMORY);
            let fd = unsafe { self.memory.get_memory_fd(&info) }
                .map_err(|e| map_vk_err("vkGetMemoryFdKHR", e))?;
            // SAFETY: the driver just made it for us
            Ok(OsHandle::Fd(unsafe { OwnedFd::from_raw_fd(fd) }))
        }

        pub(super) fn export_semaphore(&self, semaphore: vk::Semaphore) -> Result<OsHandle> {
            let info = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(SEMAPHORE);
            let fd = unsafe { self.semaphore.get_semaphore_fd(&info) }
                .map_err(|e| map_vk_err("vkGetSemaphoreFdKHR", e))?;
            // SAFETY: the driver just made it for us
            Ok(OsHandle::Fd(unsafe { OwnedFd::from_raw_fd(fd) }))
        }

        pub(super) fn import_semaphore(
            &self,
            semaphore: vk::Semaphore,
            handle: OsHandle,
        ) -> Result<()> {
            let fd = descriptor(handle)?;
            let info = vk::ImportSemaphoreFdInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(SEMAPHORE)
                .fd(fd.as_raw_fd());
            unsafe { self.semaphore.import_semaphore_fd(&info) }
                .map_err(|e| map_vk_err("vkImportSemaphoreFdKHR", e))?;
            // the driver owns it now
            let _ = fd.into_raw_fd();
            Ok(())
        }
    }

    fn descriptor(handle: OsHandle) -> Result<OwnedFd> {
        match handle {
            OsHandle::Fd(fd) => Ok(fd),
            _ => Err(misuse("not a file descriptor")),
        }
    }

    pub(super) fn import_memory(
        device: &Device,
        kind: u32,
        size: u64,
        image: vk::Image,
        handle: OsHandle,
    ) -> Result<Allocation> {
        let fd = descriptor(handle)?;
        let mut import = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(MEMORY)
            .fd(fd.as_raw_fd());
        let memory = for_one_image(device, kind, size, image, &mut import)
            .map_err(|e| map_vk_err("vkAllocateMemory", e))?;
        // the driver owns it now
        let _ = fd.into_raw_fd();
        Ok(memory)
    }
}

/// MoltenVK has neither extension, textures cross through the Metal backend there.
#[cfg(target_vendor = "apple")]
mod os {
    use zengpu_hal::OsHandle;

    use super::*;

    pub(super) const EXTENSIONS: [&CStr; 2] = [
        khr::external_memory_fd::NAME,
        khr::external_semaphore_fd::NAME,
    ];
    pub(super) const MEMORY: vk::ExternalMemoryHandleTypeFlags =
        vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
    pub(super) const SEMAPHORE: vk::ExternalSemaphoreHandleTypeFlags =
        vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD;

    const NO: GpuError = GpuError::UnsupportedFeatures(Features::SHARED_IMAGES);

    pub(super) struct Calls;

    impl Calls {
        pub(super) fn new(_: &ash::Instance, _: &Device) -> Self {
            Self
        }

        pub(super) fn export_memory(&self, _: vk::DeviceMemory) -> Result<OsHandle> {
            Err(NO)
        }

        pub(super) fn export_semaphore(&self, _: vk::Semaphore) -> Result<OsHandle> {
            Err(NO)
        }

        pub(super) fn import_semaphore(&self, _: vk::Semaphore, _: OsHandle) -> Result<()> {
            Err(NO)
        }
    }

    pub(super) fn import_memory(
        _: &Device,
        _: u32,
        _: u64,
        _: vk::Image,
        _: OsHandle,
    ) -> Result<Allocation> {
        Err(NO)
    }
}

#[cfg(all(test, not(target_vendor = "apple")))]
mod tests {
    use std::process::{Child, Command, ExitStatus, Stdio};
    use std::sync::MutexGuard;
    use std::thread::sleep;
    use std::time::Instant;
    use std::{env, process};

    use zengpu_hal::{
        AdapterRequest, GpuInstance, OsHandle, TextureRead, TextureRegion, TextureWrite,
    };

    use super::*;
    use crate::instance::VulkanInstance;

    const SIDE: u32 = 64;
    const SECONDS: Duration = Duration::from_secs(20);

    fn open() -> Option<VulkanDevice> {
        let instance = VulkanInstance::new().ok()?;
        let adapter = instance.request_vulkan_adapter()?;
        let asked = DeviceRequest {
            required: Features::SHARED_IMAGES,
            ..DeviceRequest::default()
        };
        adapter.open_headless(asked).ok()
    }

    fn two() -> Option<(VulkanDevice, VulkanDevice, MutexGuard<'static, ()>)> {
        let guard = crate::test_gpu_lock();
        Some((open()?, open()?, guard))
    }

    fn desc() -> TextureDesc {
        TextureDesc {
            width: SIDE,
            height: SIDE,
            usage: TextureUsage::RENDER_TARGET
                | TextureUsage::SAMPLED
                | TextureUsage::TRANSFER_SRC
                | TextureUsage::TRANSFER_DST,
            ..TextureDesc::default()
        }
    }

    /// Texels that tell `seed` and their place apart.
    fn picture(seed: u32) -> Vec<u8> {
        let texel = |i: u32| (i.wrapping_mul(2_654_435_761) ^ seed).to_le_bytes();
        (0..SIDE * SIDE).flat_map(texel).collect()
    }

    fn write(device: &VulkanDevice, texture: TextureHandle, seed: u32) {
        // left in the queue: a release has to send them
        let whole = TextureWrite {
            texture,
            region: TextureRegion::rect(0, 0, SIDE, SIDE),
            data: &picture(seed),
            bytes_per_row: SIDE * 4,
        };
        device.queue_texture_writes(&[whole]).unwrap();
    }

    fn read(device: &VulkanDevice, texture: TextureHandle) -> Vec<u8> {
        let whole = TextureRead::new(texture, TextureRegion::rect(0, 0, SIDE, SIDE));
        let read = device.read_textures(&[whole]).unwrap();
        read.wait(SECONDS).unwrap();
        read.bytes(0).unwrap().to_vec()
    }

    #[test]
    fn a_texture_goes_to_another_device_and_back() {
        let Some((ours, theirs, _guard)) = two() else {
            return;
        };
        let texture = ours.create_shared_texture(desc()).unwrap();
        let [there, back] = [(); 2].map(|()| ours.create_shared_timeline().unwrap());
        let far = theirs
            .import_texture(ours.export_texture(texture).unwrap())
            .unwrap();
        let [far_there, far_back] = [there, back].map(|line| {
            let shared = ours.export_timeline(line).unwrap();
            theirs.import_timeline(shared).unwrap()
        });
        for frame in 1..=3 {
            write(&ours, texture, frame);
            ours.release_shared(texture, there, u64::from(frame), &[])
                .unwrap();
            theirs
                .acquire_shared(far, far_there, u64::from(frame))
                .unwrap();
            assert!(read(&theirs, far) == picture(frame), "frame {frame} there");
            assert_eq!(
                theirs.shared_timeline_value(far_there).unwrap(),
                u64::from(frame)
            );
            write(&theirs, far, frame + 100);
            theirs
                .release_shared(far, far_back, u64::from(frame), &[])
                .unwrap();
            ours.acquire_shared(texture, back, u64::from(frame))
                .unwrap();
            assert!(
                read(&ours, texture) == picture(frame + 100),
                "frame {frame} back"
            );
        }
        // nobody waits for the gpu to let go of them
        ours.release_shared(texture, there, 4, &[]).unwrap();
        ours.destroy_texture(texture);
        ours.destroy_shared_timeline(there);
        theirs.acquire_shared(far, far_there, 4).unwrap();
        assert!(read(&theirs, far) == picture(103), "outlives the exporter");
    }

    #[test]
    fn wrong_hand_overs_are_refused() {
        let Some((ours, theirs, _guard)) = two() else {
            return;
        };
        let texture = ours.create_shared_texture(desc()).unwrap();
        let line = ours.create_shared_timeline().unwrap();
        let shared = ours.export_texture(texture).unwrap();
        let far = theirs.import_texture(shared).unwrap();
        let far_line = theirs
            .import_timeline(ours.export_timeline(line).unwrap())
            .unwrap();
        let refused = |result: Result<Point>| matches!(result, Err(GpuError::InvalidUsage(_)));

        assert!(refused(ours.acquire_shared(texture, line, 1)), "has it");
        assert!(refused(theirs.release_shared(far, far_line, 1, &[])));
        for value in [0, u64::MAX] {
            assert!(refused(ours.release_shared(texture, line, value, &[])));
        }
        let done = ours.release_shared(texture, line, 5, &[]).unwrap();
        ours.wait(done, SECONDS).unwrap();
        assert!(refused(ours.release_shared(texture, line, 6, &[])), "gone");
        theirs.acquire_shared(far, far_line, 5).unwrap();
        // the other side has moved it to 5 already
        assert!(refused(theirs.release_shared(far, far_line, 5, &[])));
        theirs.release_shared(far, far_line, 6, &[]).unwrap();

        let own = ours.create_texture(desc()).unwrap();
        assert!(refused(ours.release_shared(own, line, 9, &[])));
        assert!(ours.export_texture(own).is_err());
        assert!(theirs.export_texture(far).is_err());
        assert!(theirs.export_timeline(far_line).is_err());
        let levels = TextureDesc {
            mip_levels: 2,
            ..desc()
        };
        assert!(ours.create_shared_texture(levels).is_err());

        let mut other = ours.export_timeline(line).unwrap();
        other.gpu.0[0] ^= 1;
        assert!(matches!(
            theirs.import_timeline(other),
            Err(GpuError::Unsupported(_))
        ));
        let mut other = ours.export_texture(texture).unwrap();
        let mut gpu = other.info.gpu();
        gpu.0[0] ^= 1;
        other.info = SharedTextureInfo::new(desc(), gpu, other.info.native());
        assert!(matches!(
            theirs.import_texture(other),
            Err(GpuError::Unsupported(_))
        ));
    }

    #[test]
    fn sharing_has_to_be_asked_for() {
        let _guard = crate::test_gpu_lock();
        let device = VulkanInstance::new()
            .ok()
            .and_then(|instance| instance.request_adapter(AdapterRequest::default()))
            .and_then(|adapter| adapter.open(DeviceRequest::default()).ok());
        if let Some(device) = device {
            assert!(matches!(
                device.create_shared_texture(desc()),
                Err(GpuError::UnsupportedFeatures(Features::SHARED_IMAGES))
            ));
        }
    }

    const CHILD: &str = "ZENGPU_SHARED_TEST";

    /// The other process: this test program again, running only [`the_other_process`].
    fn spawn(shared: SharedTexture, line: SharedTimeline, then: &str) -> Child {
        let mut child = Command::new(env::current_exe().unwrap());
        child.args([
            "--exact",
            "device::shared::tests::the_other_process",
            "--nocapture",
        ]);
        let info: Vec<_> = shared.info.to_bytes().map(|b| b.to_string()).into();
        let gpu: Vec<_> = line.gpu.0.map(|b| b.to_string()).into();
        child.env(CHILD, [&*info.join(","), &*gpu.join(","), then].join(";"));
        give(child, shared.handle, line.handle)
    }

    #[cfg(windows)]
    fn give(mut child: Command, texture: OsHandle, line: OsHandle) -> Child {
        use std::io::Write;

        let mut child = child.stdin(Stdio::piped()).spawn().unwrap();
        let [texture, line] = [texture, line].map(|handle| handle.send_to(&child).unwrap());
        let mut input = child.stdin.take().unwrap();
        writeln!(input, "{texture} {line}").unwrap();
        child
    }

    #[cfg(windows)]
    fn take() -> [OsHandle; 2] {
        use std::io::stdin;

        let mut numbers = String::new();
        stdin().read_line(&mut numbers).unwrap();
        let mut numbers = numbers.split_whitespace().map(|n| n.parse().unwrap());
        // SAFETY: `give` made them for this process.
        [(); 2].map(|()| unsafe { OsHandle::from_number(numbers.next().unwrap()) })
    }

    /// As the standard streams of the child, which it inherits.
    #[cfg(unix)]
    fn give(mut child: Command, texture: OsHandle, line: OsHandle) -> Child {
        let [texture, line] = [texture, line].map(|handle| match handle {
            OsHandle::Fd(fd) => Stdio::from(fd),
            _ => panic!("not a file descriptor"),
        });
        child.stdin(texture).stdout(line).spawn().unwrap()
    }

    #[cfg(unix)]
    fn take() -> [OsHandle; 2] {
        use std::io::{stdin, stdout};
        use std::os::fd::{AsFd, BorrowedFd};
        let owned = |fd: BorrowedFd<'_>| OsHandle::Fd(fd.try_clone_to_owned().unwrap());
        [owned(stdin().as_fd()), owned(stdout().as_fd())]
    }

    fn end(mut child: Child) -> ExitStatus {
        let start = Instant::now();
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                return status;
            }
            if start.elapsed() > SECONDS {
                let _ = child.kill();
                panic!("the other process hangs");
            }
            sleep(Duration::from_millis(5));
        }
    }

    /// Does nothing by itself, see [`spawn`]. Finds picture 1 at value 1 and leaves picture 2 at
    /// value 2, or dies before.
    #[test]
    fn the_other_process() {
        let Ok(told) = env::var(CHILD) else {
            return;
        };
        let mut parts = told.split(';');
        let mut bytes = || -> Vec<u8> {
            let part = parts.next().unwrap();
            part.split(',').map(|b| b.parse().unwrap()).collect()
        };
        let (info, gpu) = (bytes(), bytes());
        let [texture, line] = take();
        let device = open().unwrap();
        let texture = device
            .import_texture(SharedTexture {
                handle: texture,
                info: SharedTextureInfo::from_bytes(&info).unwrap(),
            })
            .unwrap();
        let line = device
            .import_timeline(SharedTimeline {
                handle: line,
                gpu: GpuId(gpu.try_into().unwrap()),
            })
            .unwrap();
        device.acquire_shared(texture, line, 1).unwrap();
        assert!(read(&device, texture) == picture(1));
        if parts.next() == Some("die") {
            process::abort();
        }
        write(&device, texture, 2);
        let done = device.release_shared(texture, line, 2, &[]).unwrap();
        device.wait(done, SECONDS).unwrap();
        // a process that leaves its device open counts as dead
        drop(device);
        // skips what the test harness prints
        process::exit(0);
    }

    fn with_other_process(
        then: &str,
    ) -> Option<(
        VulkanDevice,
        TextureHandle,
        SharedTimelineHandle,
        ExitStatus,
    )> {
        let device = open()?;
        let texture = device.create_shared_texture(desc()).unwrap();
        let line = device.create_shared_timeline().unwrap();
        write(&device, texture, 1);
        device.release_shared(texture, line, 1, &[]).unwrap();
        let child = spawn(
            device.export_texture(texture).unwrap(),
            device.export_timeline(line).unwrap(),
            then,
        );
        let status = end(child);
        Some((device, texture, line, status))
    }

    #[test]
    fn a_texture_goes_to_another_process_and_back() {
        let _guard = crate::test_gpu_lock();
        let Some((device, texture, line, status)) = with_other_process("answer") else {
            return;
        };
        assert!(status.success(), "{status}");
        device.acquire_shared(texture, line, 2).unwrap();
        assert!(read(&device, texture) == picture(2));
    }

    #[test]
    fn a_dead_process_does_not_take_this_device_with_it() {
        let _guard = crate::test_gpu_lock();
        let Some((device, _, line, status)) = with_other_process("die") else {
            return;
        };
        assert!(!status.success());
        let value = device.shared_timeline_value(line);
        println!("after its death: {value:?}");
        assert!(matches!(value, Ok(1) | Err(GpuError::PeerLost)));
        let own = device.create_texture(desc()).unwrap();
        write(&device, own, 3);
        assert!(read(&device, own) == picture(3));
        assert!(!device.is_lost());
    }
}
