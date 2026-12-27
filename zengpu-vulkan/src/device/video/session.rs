//! A video session: the driver's decoder state and the reference pictures.

use super::profile::usage;
use super::*;

/// An image with its own memory, viewed as an array.
pub(super) struct Pictures {
    pub(super) image: vk::Image,
    pub(super) view: vk::ImageView,
    memory: vk::DeviceMemory,
    pub(super) layout: vk::ImageLayout,
    pub(super) layers: u32,
}

/// What a session is made for.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub(super) profile: Profile,
    /// The largest picture.
    pub(super) extent: vk::Extent2D,
    /// Pictures held, with the one being decoded.
    pub(super) slots: u32,
    /// Pictures one is predicted from, at most.
    pub(super) references: u32,
    /// Whether a picture may be shown again later.
    pub(super) keeps_output: bool,
    /// Whether a picture the hardware could not decode is an error.
    pub(super) checked: bool,
}

impl Shape {
    /// Whether a session of this shape decodes pictures of exactly `other`'s size.
    pub(super) fn holds(&self, other: &Self) -> bool {
        self.profile == other.profile && self.extent == other.extent && other.slots <= self.slots
    }
}

/// The driver's state for one stream.
pub(super) struct Session {
    pub(super) handle: vk::VideoSessionKHR,
    /// Null for a codec without.
    pub(super) parameters: vk::VideoSessionParametersKHR,
    memory: Vec<vk::DeviceMemory>,
    pub(super) shape: Shape,
    pub(super) caps: Caps,
    pub(super) references: Pictures,
    /// Where pictures are decoded to when that is not a reference.
    output: Option<Pictures>,
    /// `None` where the queue does not tell, or a damaged picture is shown as it is.
    pub(super) statuses: Option<Statuses>,
    /// Whether nothing was decoded yet.
    pub(super) fresh: bool,
}

#[cfg_attr(not(any(feature = "vp9", feature = "av1")), allow(dead_code))]
pub(super) fn too_small(size: vk::Extent2D) -> GpuError {
    let vk::Extent2D { width, height } = size;
    GpuError::Unsupported(format!("decoding video of {width}x{height}"))
}

impl Session {
    /// Whether pictures of `size`, no larger than its shape's, are decoded.
    #[cfg_attr(not(any(feature = "vp9", feature = "av1")), allow(dead_code))]
    pub(super) fn takes(&self, size: vk::Extent2D) -> bool {
        size.width >= self.caps.min.width && size.height >= self.caps.min.height
    }

    /// Fails when a picture before did.
    pub(super) fn check(&mut self, dev: &Device) -> Result<()> {
        let failed = self.statuses.as_mut().is_some_and(|all| all.failed(dev));
        if failed {
            return Err(GpuError::Video(
                "the hardware could not decode a picture".into(),
            ));
        }
        Ok(())
    }

    /// Where the picture in `slot` is put out, and the layer.
    pub(super) fn output(&self, slot: usize) -> (&Pictures, u32) {
        match &self.output {
            // one for all, when none is shown twice
            Some(output) => (output, (slot as u32).min(output.layers - 1)),
            None => (&self.references, slot as u32),
        }
    }

    /// All its images.
    pub(super) fn pictures(&self) -> impl Iterator<Item = &Pictures> {
        [Some(&self.references), self.output.as_ref()]
            .into_iter()
            .flatten()
    }

    pub(super) fn new(device: &VulkanDevice, lane: &VideoLane, shape: Shape) -> Result<Self> {
        let refuse = |what: String| Err(GpuError::Unsupported(format!("decoding {what}")));
        let profile = shape.profile;
        let Some(caps) = Caps::query(device, lane, profile) else {
            return refuse(profile.to_string());
        };
        let extent = shape.extent;
        let fits = (caps.min.width..=caps.max.width).contains(&extent.width)
            && (caps.min.height..=caps.max.height).contains(&extent.height);
        if !fits {
            return refuse(format!("{profile} of {}x{}", extent.width, extent.height));
        }
        if shape.slots > caps.max_slots || shape.references > caps.max_references {
            return refuse(format!(
                "{profile} with {} reference pictures",
                shape.slots - 1
            ));
        }
        let format = profile.format();
        let handle = with_profile(profile, |profile| {
            let info = vk::VideoSessionCreateInfoKHR::default()
                .queue_family_index(lane.family)
                .video_profile(profile)
                .picture_format(format)
                .reference_picture_format(format)
                .max_coded_extent(extent)
                .max_dpb_slots(shape.slots)
                .max_active_reference_pictures(shape.references)
                .std_header_version(&caps.header);
            let mut handle = vk::VideoSessionKHR::null();
            let create = lane.coding.fp().create_video_session_khr;
            unsafe { create(device.inner.device.handle(), &info, null(), &mut handle) }
                .result_with_success(handle)
        })
        .map_err(|e| map_vk_err("vkCreateVideoSessionKHR", e))?;
        // whole from here on, so a step that fails frees what the ones before made
        let mut session = Self {
            handle,
            parameters: vk::VideoSessionParametersKHR::null(),
            memory: Vec::new(),
            shape,
            caps,
            references: Pictures::none(vk::ImageLayout::VIDEO_DECODE_DPB_KHR, shape.slots),
            output: None,
            statuses: None,
            fresh: true,
        };
        match session.fill(device, lane) {
            Ok(()) => Ok(session),
            Err(error) => {
                session.destroy(device, lane);
                Err(error)
            }
        }
    }

    fn fill(&mut self, device: &VulkanDevice, lane: &VideoLane) -> Result<()> {
        self.bind_memory(device, lane)?;
        if lane.tells_status && self.shape.checked {
            let statuses = Statuses::new(device, self.shape.profile, upload::COUNT)?;
            self.statuses = Some(statuses);
        }
        let both = self.caps.coincide;
        let usage = if both {
            usage::REFERENCE | usage::OUTPUT
        } else {
            usage::REFERENCE
        };
        let mut references = Pictures::none(self.references.layout, self.references.layers);
        let made = self.make_pictures(device, lane, usage, &mut references);
        self.references = references;
        made?;
        if both {
            return Ok(());
        }
        let layers = if self.shape.keeps_output {
            self.shape.slots
        } else {
            1
        };
        let mut output = Pictures::none(vk::ImageLayout::VIDEO_DECODE_DST_KHR, layers);
        let made = self.make_pictures(device, lane, usage::OUTPUT, &mut output);
        self.output = Some(output);
        made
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
            // even at least, for the chroma
            width: self.shape.extent.width.next_multiple_of(block.width.max(2)),
            height: self
                .shape
                .extent
                .height
                .next_multiple_of(block.height.max(2)),
            depth: 1,
        };
        let format = self.shape.profile.format();
        pictures.image = with_profile(self.shape.profile, |profile| {
            let mut profiles = vk::VideoProfileListInfoKHR {
                profile_count: 1,
                p_profiles: profile,
                ..Default::default()
            };
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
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
            .format(format)
            .subresource_range(pictures.layers(0, pictures.layers))
            .push_next(&mut view_usage);
        pictures.view = unsafe { dev.create_image_view(&info, None) }
            .map_err(|e| map_vk_err("vkCreateImageView", e))?;
        Ok(())
    }

    /// Hands the driver the parameter sets in `codec`. The GPU must be done with the ones before.
    pub(super) fn set_parameters<T: vk::ExtendsVideoSessionParametersCreateInfoKHR>(
        &mut self,
        device: &VulkanDevice,
        lane: &VideoLane,
        codec: &mut T,
    ) -> Result<()> {
        let info = vk::VideoSessionParametersCreateInfoKHR::default()
            .video_session(self.handle)
            .push_next(codec);
        let mut made = vk::VideoSessionParametersKHR::null();
        let create = lane.coding.fp().create_video_session_parameters_khr;
        unsafe { create(device.inner.device.handle(), &info, null(), &mut made) }
            .result()
            .map_err(|e| map_vk_err("vkCreateVideoSessionParametersKHR", e))?;
        self.drop_parameters(device, lane);
        self.parameters = made;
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
        if let Some(statuses) = &self.statuses {
            statuses.destroy(dev);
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
    fn none(layout: vk::ImageLayout, layers: u32) -> Self {
        Self {
            image: vk::Image::null(),
            view: vk::ImageView::null(),
            memory: vk::DeviceMemory::null(),
            layout,
            layers,
        }
    }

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
