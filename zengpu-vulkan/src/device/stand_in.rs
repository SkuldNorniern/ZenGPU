//! What a bindless slot holds while no resource is bound there: a small picture and a buffer of
//! zeros. A shader that reads a freed or never bound slot gets zeros and not freed memory, which
//! would lose the device.

use super::*;
use crate::barrier;

/// Bytes of the buffer. Past them the checks of robust buffer access answer, where the device
/// has them.
const BUFFER_BYTES: u64 = 64 << 10;

/// Slots of each table.
#[derive(Clone, Copy)]
pub(super) struct Tables {
    pub(super) buffers: u32,
    pub(super) textures: u32,
    pub(super) arrays: u32,
    /// Level views too. 0 without a storage-image table.
    pub(super) storage: u32,
    pub(super) u64_table: bool,
}

pub(super) struct StandIn {
    device: Device,
    set: vk::DescriptorSet,
    tables: Tables,
    image: vk::Image,
    view: vk::ImageView,
    array_view: vk::ImageView,
    sampler: vk::Sampler,
    image_memory: vk::DeviceMemory,
    buffer: vk::Buffer,
    buffer_memory: vk::DeviceMemory,
}

impl StandIn {
    /// Its contents are undefined until [`Self::record_clear`] ran.
    pub(super) fn new(
        inner: &VulkanDeviceInner,
        set: vk::DescriptorSet,
        tables: Tables,
    ) -> Result<Self> {
        let mut made = Self {
            device: inner.device.clone(),
            set,
            tables,
            image: vk::Image::null(),
            view: vk::ImageView::null(),
            array_view: vk::ImageView::null(),
            sampler: vk::Sampler::null(),
            image_memory: vk::DeviceMemory::null(),
            buffer: vk::Buffer::null(),
            buffer_memory: vk::DeviceMemory::null(),
        };
        if let Err(error) = made.make(inner) {
            // SAFETY: nothing uses it yet, and what was not made is null
            unsafe { made.destroy() };
            return Err(error);
        }
        Ok(made)
    }

    fn make(&mut self, inner: &VulkanDeviceInner) -> Result<()> {
        let failed = |e| map_vk_err("stand-in for free slots", e);
        let allocate = |needs: vk::MemoryRequirements| {
            let types = inner.memory_properties.memory_types_as_slice();
            let fits = |at: &usize| needs.memory_type_bits & (1 << at) != 0;
            let local = |at: &usize| {
                let flags = types[*at].property_flags;
                flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            };
            let kind = (0..types.len()).filter(fits).find(local);
            let kind = kind.ok_or(GpuError::OutOfMemory(MemoryUsage::GpuOnly))?;
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(kind as u32);
            // SAFETY: the type is one of this device
            unsafe { inner.device.allocate_memory(&info, None) }.map_err(failed)
        };
        let dev = &inner.device;
        let (sharing, families) = inner.sharing();
        let stored = match self.tables.storage {
            0 => vk::ImageUsageFlags::empty(),
            _ => vk::ImageUsageFlags::STORAGE,
        };
        let image = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | stored)
            .sharing_mode(sharing)
            .queue_family_indices(families);
        let buffer = vk::BufferCreateInfo::default()
            .size(BUFFER_BYTES)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(sharing)
            .queue_family_indices(families);
        // SAFETY: plain objects of a live device, each bound to memory made for it
        unsafe {
            self.image = dev.create_image(&image, None).map_err(failed)?;
            self.image_memory = allocate(dev.get_image_memory_requirements(self.image))?;
            dev.bind_image_memory(self.image, self.image_memory, 0)
                .map_err(failed)?;
            let view = |kind| {
                let info = vk::ImageViewCreateInfo::default()
                    .image(self.image)
                    .view_type(kind)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(WHOLE);
                dev.create_image_view(&info, None).map_err(failed)
            };
            self.view = view(vk::ImageViewType::TYPE_2D)?;
            self.array_view = view(vk::ImageViewType::TYPE_2D_ARRAY)?;
            self.sampler = dev
                .create_sampler(&vk::SamplerCreateInfo::default(), None)
                .map_err(failed)?;
            self.buffer = dev.create_buffer(&buffer, None).map_err(failed)?;
            self.buffer_memory = allocate(dev.get_buffer_memory_requirements(self.buffer))?;
            dev.bind_buffer_memory(self.buffer, self.buffer_memory, 0)
                .map_err(failed)
        }
    }

    /// Zeros in both, and the picture in the layout its descriptors say.
    pub(super) fn record_clear(&self, cmd: vk::CommandBuffer) {
        let layout = |from, to, src, dst| barrier::image(self.image, WHOLE, (from, to), src, dst);
        let cleared = vk::AccessFlags::TRANSFER_WRITE;
        let used = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
        let begin = layout(
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::empty(),
            cleared,
        );
        let end = layout(
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            cleared,
            used,
        );
        let filled = barrier::buffer(self.buffer, 0, vk::WHOLE_SIZE, cleared, used);
        let (top, copy, all) = (
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::ALL_COMMANDS,
        );
        let dev = &self.device;
        // SAFETY: `cmd` is recording on this device and both live as long as it
        unsafe {
            barrier::submit(dev, cmd, top, copy, &[], &[], &[begin]);
            let none = vk::ClearColorValue { float32: [0.0; 4] };
            dev.cmd_clear_color_image(cmd, self.image, vk::ImageLayout::GENERAL, &none, &[WHOLE]);
            dev.cmd_fill_buffer(cmd, self.buffer, 0, vk::WHOLE_SIZE, 0);
            barrier::submit(dev, cmd, copy, all, &[], &[filled], &[end]);
        }
    }

    /// Puts it in every slot of every table.
    pub(super) fn fill(&self) {
        let Tables {
            buffers,
            textures,
            arrays,
            storage,
            ..
        } = self.tables;
        self.buffers(0, buffers);
        self.images(SSBO_BINDING_TEXTURES, 0, textures);
        self.images(SSBO_BINDING_TEXTURE_ARRAYS, 0, arrays);
        self.images(STORAGE_IMAGE_BINDING, 0, storage);
    }

    /// Takes the place of `texture`, bound at `index`, in all its slots. Before it is destroyed
    /// and before a slot of it is free again.
    pub(super) fn replace_texture(&self, index: u32, texture: &VulkanTexture) {
        if texture.bound_sampler.is_some() {
            self.images(SSBO_BINDING_TEXTURES, index, 1);
        }
        if let Some(array) = &texture.array_binding {
            self.images(SSBO_BINDING_TEXTURE_ARRAYS, array.slot, 1);
        }
        if texture.usage.contains(vk::ImageUsageFlags::STORAGE) {
            self.images(STORAGE_IMAGE_BINDING, index, 1);
        }
        for level in &texture.level_views {
            self.replace_level(level);
        }
    }

    /// Takes the place of `buffer`, whose slot is `index`. Before it is destroyed and before the
    /// slot is free again.
    pub(super) fn replace_buffer(&self, index: u32, buffer: &VulkanBuffer) {
        if buffer.usage.contains(BufferUsage::STORAGE) && index < self.tables.buffers {
            self.buffers(index, 1);
        }
    }

    /// Takes the place of a level view, as [`Self::replace_texture`].
    pub(super) fn replace_level(&self, level: &LevelView) {
        self.images(STORAGE_IMAGE_BINDING, level.slot, 1);
    }

    fn images(&self, binding: u32, first: u32, count: u32) {
        if count == 0 {
            return;
        }
        let (view, sampler, kind) = match binding {
            STORAGE_IMAGE_BINDING => (
                self.view,
                vk::Sampler::null(),
                vk::DescriptorType::STORAGE_IMAGE,
            ),
            SSBO_BINDING_TEXTURE_ARRAYS => (
                self.array_view,
                self.sampler,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            ),
            _ => (
                self.view,
                self.sampler,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            ),
        };
        let info = vk::DescriptorImageInfo {
            sampler,
            image_view: view,
            image_layout: vk::ImageLayout::GENERAL,
        };
        let infos = vec![info; count as usize];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(binding)
            .dst_array_element(first)
            .descriptor_type(kind)
            .image_info(&infos);
        // SAFETY: the slots are in the table, and no shader is to read them
        unsafe { self.device.update_descriptor_sets(&[write], &[]) };
    }

    fn buffers(&self, first: u32, count: u32) {
        let info = vk::DescriptorBufferInfo {
            buffer: self.buffer,
            offset: 0,
            range: vk::WHOLE_SIZE,
        };
        let infos = vec![info; count as usize];
        let write = |binding| {
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(binding)
                .dst_array_element(first)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&infos)
        };
        let writes = [
            write(SSBO_BINDING_F32),
            write(SSBO_BINDING_U32),
            write(SSBO_BINDING_I32),
            write(SSBO_BINDING_U64),
        ];
        let tables = if self.tables.u64_table { 4 } else { 3 };
        // SAFETY: as in `images`
        unsafe { self.device.update_descriptor_sets(&writes[..tables], &[]) };
    }

    /// # Safety
    /// The gpu is done with every list that could read a slot.
    pub(super) unsafe fn destroy(&self) {
        // SAFETY: the caller vouches for it, null handles are ignored
        unsafe {
            self.device.destroy_sampler(self.sampler, None);
            self.device.destroy_image_view(self.array_view, None);
            self.device.destroy_image_view(self.view, None);
            self.device.destroy_image(self.image, None);
            self.device.free_memory(self.image_memory, None);
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.buffer_memory, None);
        }
    }
}

const WHOLE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};
