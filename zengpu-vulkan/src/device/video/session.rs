//! A video session: the driver's decoder state, the parameter sets and the reference pictures.

use super::headers::{StdPps, StdSps};
use super::profile::{Caps, FORMAT, usage};
use super::*;
use zengpu_video::h264::Sps;

/// An image with its own memory, viewed as an array.
pub(super) struct Pictures {
    pub(super) image: vk::Image,
    pub(super) view: vk::ImageView,
    memory: vk::DeviceMemory,
    pub(super) layout: vk::ImageLayout,
    pub(super) layers: u32,
}

/// The driver's state for one stream, for one size and profile.
pub(super) struct Session {
    pub(super) handle: vk::VideoSessionKHR,
    pub(super) parameters: vk::VideoSessionParametersKHR,
    memory: Vec<vk::DeviceMemory>,
    profile: u8,
    pub(super) extent: vk::Extent2D,
    pub(super) caps: Caps,
    pub(super) references: Pictures,
    /// Where pictures are decoded to when that is not a reference.
    pub(super) output: Option<Pictures>,
    /// Whether nothing was decoded yet.
    pub(super) fresh: bool,
    /// Whether the parameter sets changed since.
    pub(super) outdated: bool,
}

/// How many pictures a stream of `sps` needs: its references and the one being decoded.
fn slots(sps: &Sps) -> u32 {
    u32::from(sps.max_refs.max(1)) + 1
}

fn coded(sps: &Sps) -> vk::Extent2D {
    let (width, height) = sps.coded();
    vk::Extent2D { width, height }
}

impl Session {
    /// Whether it decodes pictures of `sps`.
    pub(super) fn fits(&self, sps: &Sps) -> bool {
        self.profile == sps.profile
            && self.extent == coded(sps)
            && slots(sps) <= self.references.layers
    }

    pub(super) fn profile(&self) -> u8 {
        self.profile
    }

    /// How many pictures it holds.
    pub(super) fn slots(&self) -> usize {
        self.references.layers as usize
    }

    pub(super) fn new(
        device: &VulkanDevice,
        lane: &VideoLane,
        sps: &Sps,
        sets: &ParameterSets,
    ) -> Result<Self> {
        let refuse = |what: String| Err(GpuError::Unsupported(format!("decoding H.264 {what}")));
        let Some(caps) = Caps::query(device, lane, sps.profile) else {
            return refuse(format!("profile {}", sps.profile));
        };
        let (extent, slots) = (coded(sps), slots(sps));
        let fits = (caps.min.width..=caps.max.width).contains(&extent.width)
            && (caps.min.height..=caps.max.height).contains(&extent.height);
        if !fits {
            return refuse(format!("of {}x{}", extent.width, extent.height));
        }
        if slots > caps.max_slots || slots - 1 > caps.max_references {
            return refuse(format!("with {} reference pictures", slots - 1));
        }
        let handle = with_profile(sps.profile, |profile| {
            let info = vk::VideoSessionCreateInfoKHR::default()
                .queue_family_index(lane.family)
                .video_profile(profile)
                .picture_format(FORMAT)
                .reference_picture_format(FORMAT)
                .max_coded_extent(extent)
                .max_dpb_slots(slots)
                .max_active_reference_pictures(slots - 1)
                .std_header_version(&caps.header);
            let mut handle = vk::VideoSessionKHR::null();
            let create = lane.coding.fp().create_video_session_khr;
            unsafe { create(device.inner.device.handle(), &info, null(), &mut handle) }
                .result_with_success(handle)
        })
        .map_err(|e| map_vk_err("vkCreateVideoSessionKHR", e))?;
        let none = |layout| Pictures {
            image: vk::Image::null(),
            view: vk::ImageView::null(),
            memory: vk::DeviceMemory::null(),
            layout,
            layers: slots,
        };
        // whole from here on, so a step that fails frees what the ones before made
        let mut session = Self {
            handle,
            parameters: vk::VideoSessionParametersKHR::null(),
            memory: Vec::new(),
            profile: sps.profile,
            extent,
            caps,
            references: none(vk::ImageLayout::VIDEO_DECODE_DPB_KHR),
            output: None,
            fresh: true,
            outdated: true,
        };
        match session.fill(device, lane, sets) {
            Ok(()) => Ok(session),
            Err(error) => {
                session.destroy(device, lane);
                Err(error)
            }
        }
    }

    fn fill(
        &mut self,
        device: &VulkanDevice,
        lane: &VideoLane,
        sets: &ParameterSets,
    ) -> Result<()> {
        self.bind_memory(device, lane)?;
        if self.caps.coincide {
            self.make_references(device, lane, usage::REFERENCE | usage::OUTPUT)?;
        } else {
            self.make_references(device, lane, usage::REFERENCE)?;
            let mut output = Pictures {
                image: vk::Image::null(),
                view: vk::ImageView::null(),
                memory: vk::DeviceMemory::null(),
                layout: vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                layers: 1,
            };
            let made = self.make_pictures(device, lane, usage::OUTPUT, &mut output);
            self.output = Some(output);
            made?;
        }
        self.set_parameters(device, lane, sets)
    }

    fn bind_memory(&mut self, device: &VulkanDevice, lane: &VideoLane) -> Result<()> {
        let dev = &device.inner.device;
        let query = lane.coding.fp().get_video_session_memory_requirements_khr;
        let mut count = 0;
        unsafe { query(dev.handle(), self.handle, &mut count, null_mut()) }
            .result()
            .map_err(|e| map_vk_err("vkGetVideoSessionMemoryRequirementsKHR", e))?;
        let mut needs = vec![vk::VideoSessionMemoryRequirementsKHR::default(); count as usize];
        unsafe { query(dev.handle(), self.handle, &mut count, needs.as_mut_ptr()) }
            .result()
            .map_err(|e| map_vk_err("vkGetVideoSessionMemoryRequirementsKHR", e))?;
        let mut binds = Vec::with_capacity(needs.len());
        for need in &needs {
            let memory = allocate(device, need.memory_requirements, None)?;
            self.memory.push(memory);
            binds.push(
                vk::BindVideoSessionMemoryInfoKHR::default()
                    .memory_bind_index(need.memory_bind_index)
                    .memory(memory)
                    .memory_size(need.memory_requirements.size),
            );
        }
        let bind = lane.coding.fp().bind_video_session_memory_khr;
        let count = binds.len() as u32;
        unsafe { bind(dev.handle(), self.handle, count, binds.as_ptr()) }
            .result()
            .map_err(|e| map_vk_err("vkBindVideoSessionMemoryKHR", e))
    }

    fn make_references(
        &mut self,
        device: &VulkanDevice,
        lane: &VideoLane,
        usage: vk::ImageUsageFlags,
    ) -> Result<()> {
        let mut references = Pictures {
            image: vk::Image::null(),
            view: vk::ImageView::null(),
            memory: vk::DeviceMemory::null(),
            ..self.references
        };
        let made = self.make_pictures(device, lane, usage, &mut references);
        self.references = references;
        made
    }

    /// Fills `pictures` in. What was made before a failure stays in it, to be freed.
    fn make_pictures(
        &self,
        device: &VulkanDevice,
        lane: &VideoLane,
        usage: vk::ImageUsageFlags,
        pictures: &mut Pictures,
    ) -> Result<()> {
        let dev = &device.inner.device;
        let block = self.caps.granularity;
        let families = [lane.family, device.inner.queue_family];
        let extent = vk::Extent3D {
            width: self.extent.width.next_multiple_of(block.width.max(1)),
            height: self.extent.height.next_multiple_of(block.height.max(1)),
            depth: 1,
        };
        pictures.image = with_profile(self.profile, |profile| {
            let mut profiles = vk::VideoProfileListInfoKHR {
                profile_count: 1,
                p_profiles: profile,
                ..Default::default()
            };
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(FORMAT)
                .extent(extent)
                .mip_levels(1)
                .array_layers(pictures.layers)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&families)
                .push_next(&mut profiles);
            unsafe { dev.create_image(&info, None) }
        })
        .map_err(|e| map_vk_err("vkCreateImage", e))?;
        let needs = unsafe { dev.get_image_memory_requirements(pictures.image) };
        pictures.memory = allocate(device, needs, Some(pictures.image))?;
        unsafe { dev.bind_image_memory(pictures.image, pictures.memory, 0) }
            .map_err(|e| map_vk_err("vkBindImageMemory", e))?;
        // the view is for the video queue only, and may not claim the other uses
        let mut view_usage = vk::ImageViewUsageCreateInfo::default()
            .usage(usage & !vk::ImageUsageFlags::TRANSFER_SRC);
        let info = vk::ImageViewCreateInfo::default()
            .image(pictures.image)
            .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
            .format(FORMAT)
            .subresource_range(pictures.layers(0, pictures.layers))
            .push_next(&mut view_usage);
        pictures.view = unsafe { dev.create_image_view(&info, None) }
            .map_err(|e| map_vk_err("vkCreateImageView", e))?;
        Ok(())
    }

    /// Hands the driver all of `sets`. The GPU must be done with the ones before.
    pub(super) fn set_parameters(
        &mut self,
        device: &VulkanDevice,
        lane: &VideoLane,
        sets: &ParameterSets,
    ) -> Result<()> {
        let sequences: Vec<StdSps> = sets.sequences.values().map(StdSps::new).collect();
        // one that names a sequence set not sent yet has to wait
        let known = sets.pictures.values();
        let known = known.filter(|pps| sets.sequences.contains_key(&pps.sps));
        let pictures: Vec<StdPps> = known.map(StdPps::new).collect();
        let sps: Vec<_> = sequences.iter().map(|sps| sps.set).collect();
        let pps: Vec<_> = pictures.iter().map(|pps| pps.set).collect();
        let add = vk::VideoDecodeH264SessionParametersAddInfoKHR::default()
            .std_sp_ss(&sps)
            .std_pp_ss(&pps);
        let mut h264 = vk::VideoDecodeH264SessionParametersCreateInfoKHR::default()
            .max_std_sps_count(sps.len() as u32)
            .max_std_pps_count(pps.len() as u32)
            .parameters_add_info(&add);
        let info = vk::VideoSessionParametersCreateInfoKHR::default()
            .video_session(self.handle)
            .push_next(&mut h264);
        let mut made = vk::VideoSessionParametersKHR::null();
        let create = lane.coding.fp().create_video_session_parameters_khr;
        unsafe { create(device.inner.device.handle(), &info, null(), &mut made) }
            .result()
            .map_err(|e| map_vk_err("vkCreateVideoSessionParametersKHR", e))?;
        self.drop_parameters(device, lane);
        self.parameters = made;
        self.outdated = false;
        Ok(())
    }

    fn drop_parameters(&mut self, device: &VulkanDevice, lane: &VideoLane) {
        let destroy = lane.coding.fp().destroy_video_session_parameters_khr;
        let old = mem::replace(&mut self.parameters, vk::VideoSessionParametersKHR::null());
        unsafe { destroy(device.inner.device.handle(), old, null()) };
    }

    pub(super) fn destroy(mut self, device: &VulkanDevice, lane: &VideoLane) {
        let dev = &device.inner.device;
        self.drop_parameters(device, lane);
        for pictures in [Some(self.references), self.output].into_iter().flatten() {
            pictures.destroy(dev);
        }
        let destroy = lane.coding.fp().destroy_video_session_khr;
        unsafe {
            destroy(dev.handle(), self.handle, null());
            for memory in self.memory {
                dev.free_memory(memory, None);
            }
        }
    }
}

impl Pictures {
    /// `count` layers from `first`, both planes of each.
    pub(super) fn layers(&self, first: u32, count: u32) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            base_array_layer: first,
            layer_count: count,
            ..COLOR_SUBRESOURCE
        }
    }

    fn destroy(self, dev: &Device) {
        unsafe {
            dev.destroy_image_view(self.view, None);
            dev.destroy_image(self.image, None);
            dev.free_memory(self.memory, None);
        }
    }
}

/// Memory for `needs`, on the device when it can be.
fn allocate(
    device: &VulkanDevice,
    needs: vk::MemoryRequirements,
    image: Option<vk::Image>,
) -> Result<vk::DeviceMemory> {
    let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let bits = needs.memory_type_bits;
    let kind = device
        .find_memory_type(bits, local)
        .or_else(|| device.find_memory_type(bits, vk::MemoryPropertyFlags::empty()))
        .ok_or(GpuError::OutOfMemory(MemoryUsage::GpuOnly))?;
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image.unwrap_or_default());
    let mut info = vk::MemoryAllocateInfo::default()
        .allocation_size(needs.size)
        .memory_type_index(kind);
    if image.is_some() {
        info = info.push_next(&mut dedicated);
    }
    unsafe { device.inner.device.allocate_memory(&info, None) }
        .map_err(|e| map_vk_err("vkAllocateMemory", e))
}
