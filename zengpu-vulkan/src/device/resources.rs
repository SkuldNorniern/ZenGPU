use std::mem::take;

use super::memory::{Allocation, Need};
use super::shared::Origin;
use super::transfer::stale_texture;
use super::*;
use crate::barrier::Batch;

impl VulkanDevice {
    pub(super) fn create_texture_impl(&self, desc: TextureDesc) -> Result<TextureHandle> {
        self.make_texture(desc, Origin::Own)
    }

    /// An image of our own and its memory.
    fn make_image(&self, info: &vk::ImageCreateInfo<'_>) -> Result<(vk::Image, Allocation)> {
        let image = unsafe {
            self.inner
                .device
                .create_image(info, None)
                .map_err(|e| GpuError::Backend(format!("vkCreateImage: {e}")))?
        };
        let need = Need::image(&self.inner.device, image);
        let allocation = self
            .find_memory_type(
                need.memory.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .and_then(|kind| {
                let mut pool = self.image_memory.lock().unwrap();
                pool.allocate(
                    &self.inner.device,
                    &self.inner.memory_properties,
                    kind,
                    need,
                )
            });
        let Some(allocation) = allocation else {
            unsafe { self.inner.device.destroy_image(image, None) };
            return Err(GpuError::OutOfMemory(MemoryUsage::GpuOnly));
        };
        if let Err(e) = unsafe {
            self.inner
                .device
                .bind_image_memory(image, allocation.memory(), allocation.offset())
        } {
            unsafe { self.inner.device.destroy_image(image, None) };
            return Err(GpuError::Backend(format!("vkBindImageMemory: {e}")));
        }
        Ok((image, allocation))
    }

    pub(super) fn make_texture(
        &self,
        desc: TextureDesc,
        origin: Origin<'_>,
    ) -> Result<TextureHandle> {
        desc.check_transfer()?;
        self.collect_garbage();
        if desc.format.is_compressed() {
            let caps = self.format_caps(desc.format);
            let drawn_or_stored = [
                TextureUsage::RENDER_TARGET,
                TextureUsage::DEPTH_STENCIL,
                TextureUsage::STORAGE,
            ]
            .into_iter()
            .any(|u| desc.usage.contains(u));
            if !caps.sampled {
                return Err(GpuError::Unsupported(format!(
                    "{:?} is not supported on this device",
                    desc.format
                )));
            }
            if drawn_or_stored {
                return Err(GpuError::Unsupported(format!(
                    "{:?} is sampled only: no render target, depth or storage use",
                    desc.format
                )));
            }
        }
        let depth_stencil = desc.format.is_depth_stencil();
        if desc.usage.contains(TextureUsage::DEPTH_STENCIL) && !depth_stencil {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                "DEPTH_STENCIL usage requires a depth/stencil format".into(),
            )));
        }
        let mip_levels = desc.mip_levels.max(1);
        let array_layers = desc.array_layers.max(1);
        let depth = if desc.dimension == TexDim::D3 {
            desc.depth.max(1)
        } else {
            1
        };
        if desc.dimension == TexDim::Cube && array_layers != 6 {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                format!("TexDim::Cube requires array_layers == 6, got {array_layers}"),
            )));
        }
        let storage = desc.usage.contains(TextureUsage::STORAGE);
        if storage {
            if desc.dimension != TexDim::D2 {
                return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                    "a STORAGE texture must be 2D".into(),
                )));
            }
            if self.bindless.storage_capacity == 0 {
                return Err(GpuError::Unsupported(
                    "this device cannot store to textures from compute".into(),
                ));
            }
            if !self.format_caps(desc.format).storage {
                return Err(GpuError::Unsupported(format!(
                    "{:?} cannot be a storage texture on this device",
                    desc.format
                )));
            }
        }

        let format = self.inner.vk_format(desc.format);
        let mut usage = vk::ImageUsageFlags::empty();
        if desc.usage.contains(TextureUsage::SAMPLED) {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }
        if desc.usage.contains(TextureUsage::STORAGE) {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        if desc.usage.contains(TextureUsage::RENDER_TARGET) {
            usage |= if depth_stencil {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            } else {
                vk::ImageUsageFlags::COLOR_ATTACHMENT
            };
        }
        if desc.usage.contains(TextureUsage::DEPTH_STENCIL) {
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        }
        if desc.usage.contains(TextureUsage::TRANSFER_SRC) {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        if desc.usage.contains(TextureUsage::TRANSFER_DST) {
            usage |= vk::ImageUsageFlags::TRANSFER_DST;
        }

        let image_type = match desc.dimension {
            TexDim::D2 | TexDim::Cube => vk::ImageType::TYPE_2D,
            TexDim::D3 => vk::ImageType::TYPE_3D,
        };
        let flags = if desc.dimension == TexDim::Cube {
            vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            vk::ImageCreateFlags::empty()
        };

        let (sharing_mode, families) = self.inner.sharing();
        let image_info = vk::ImageCreateInfo {
            flags,
            image_type,
            format,
            extent: vk::Extent3D {
                width: desc.width,
                height: desc.height,
                depth,
            },
            mip_levels,
            array_layers,
            samples: vk::SampleCountFlags::TYPE_1,
            tiling: vk::ImageTiling::OPTIMAL,
            usage,
            initial_layout: vk::ImageLayout::UNDEFINED,
            sharing_mode,
            queue_family_index_count: families.len() as u32,
            p_queue_family_indices: families.as_ptr(),
            ..Default::default()
        };
        let theirs = matches!(origin, Origin::Theirs(..));
        let (image, allocation, crossing) = match origin {
            Origin::Own => {
                let (image, allocation) = self.make_image(&image_info)?;
                (image, allocation, None)
            }
            shared => self.make_shared_image(desc, image_info, shared)?,
        };
        let view_type = match desc.dimension {
            TexDim::D2 if array_layers > 1 => vk::ImageViewType::TYPE_2D_ARRAY,
            TexDim::D2 => vk::ImageViewType::TYPE_2D,
            TexDim::D3 => vk::ImageViewType::TYPE_3D,
            TexDim::Cube => vk::ImageViewType::CUBE,
        };
        let copies = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let copy_only = copies.contains(usage);
        // Vulkan takes no view of an image that is only copied
        let view = if copy_only {
            vk::ImageView::null()
        } else {
            unsafe {
                match self.inner.device.create_image_view(
                    &vk::ImageViewCreateInfo {
                        image,
                        view_type,
                        format,
                        subresource_range: vk::ImageSubresourceRange {
                            aspect_mask: if depth_stencil {
                                if desc.format == Format::Depth24PlusStencil8
                                    && !desc.usage.contains(TextureUsage::SAMPLED)
                                {
                                    vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
                                } else {
                                    vk::ImageAspectFlags::DEPTH
                                }
                            } else {
                                vk::ImageAspectFlags::COLOR
                            },
                            base_mip_level: 0,
                            level_count: mip_levels,
                            base_array_layer: 0,
                            layer_count: array_layers,
                        },
                        ..Default::default()
                    },
                    None,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        self.inner.device.destroy_image(image, None);
                        return Err(GpuError::Backend(format!("vkCreateImageView: {e}")));
                    }
                }
            }
        };
        let storage_view = if storage && (mip_levels > 1 || array_layers > 1) {
            unsafe {
                match self.inner.device.create_image_view(
                    &vk::ImageViewCreateInfo {
                        image,
                        view_type: vk::ImageViewType::TYPE_2D,
                        format,
                        subresource_range: vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                        ..Default::default()
                    },
                    None,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        self.inner.device.destroy_image_view(view, None);
                        self.inner.device.destroy_image(image, None);
                        return Err(GpuError::Backend(format!("vkCreateImageView: {e}")));
                    }
                }
            }
        } else {
            vk::ImageView::null()
        };
        let texture = VulkanTexture {
            image,
            view,
            _allocation: allocation,
            format,
            extent: vk::Extent2D {
                width: desc.width,
                height: desc.height,
            },
            depth,
            mip_levels,
            array_layers,
            usage,
            hal_format: desc.format,
            aspects: match desc.format {
                Format::Depth24PlusStencil8 => {
                    vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
                }
                _ if depth_stencil => vk::ImageAspectFlags::DEPTH,
                _ => vk::ImageAspectFlags::COLOR,
            },
            resting: self
                .inner
                .image_rules
                .rest(usage, mip_levels > 1 || array_layers > 1),
            storage_view,
            draw_views: Vec::new(),
            level_views: Vec::new(),
            bound_sampler: None,
            array_binding: None,
            array_view: view_type == vk::ImageViewType::TYPE_2D_ARRAY,
            crossing,
        };
        // one of theirs has texels already
        if !theirs {
            self.queues
                .prepare(texture.part(0..mip_levels, 0..array_layers));
        }
        let handle = self.textures.lock().unwrap().insert(texture);
        if storage && let Err(e) = self.bind_storage_texture(handle) {
            self.destroy_texture(handle);
            return Err(e);
        }
        Ok(handle)
    }

    /// Registers the 2D-array `texture` in the array table, for `texture_arrays` in ZSL: the shader
    /// samples `table[slot].sample(uv, layer)`. Returns the slot, the same one on a repeat call
    /// with the same sampler; a new sampler rewrites it. Layers are kept in layers, so one
    /// texture holds many tiles.
    ///
    /// `None` for a stale handle or sampler, a texture without `SAMPLED`, one that is not a 2D array
    /// (`array_layers >= 2`), or when the table is full or the device made none; see
    /// `DeviceLimits::max_texture_array_layers`. Slots are not texture indices: they free when the
    /// texture is destroyed.
    pub fn bind_texture_array(
        &self,
        texture: TextureHandle,
        sampler: SamplerHandle,
    ) -> Option<u32> {
        if self.bindless.array_capacity == 0 {
            return None;
        }
        let mut textures = self.textures.lock().unwrap();
        let tex = textures.get_mut(texture)?;
        let samplers = self.samplers.lock().unwrap();
        let vk_sampler = *samplers.get(sampler)?;
        if !tex.array_view || !tex.usage.contains(vk::ImageUsageFlags::SAMPLED) {
            return None;
        }
        if let Some(binding) = &tex.array_binding
            && binding.sampler == sampler
        {
            return Some(binding.slot);
        }
        let slot = match &tex.array_binding {
            Some(binding) => binding.slot,
            None => self.bindless.array_slots.lock().unwrap().pop()?,
        };
        let info = vk::DescriptorImageInfo {
            sampler: vk_sampler,
            image_view: tex.view,
            image_layout: tex.resting,
        };
        let write = vk::WriteDescriptorSet {
            dst_set: self.bindless.set,
            dst_binding: SSBO_BINDING_TEXTURE_ARRAYS,
            dst_array_element: slot,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            p_image_info: &info,
            ..Default::default()
        };
        unsafe {
            self.inner.device.update_descriptor_sets(&[write], &[]);
        }
        tex.array_binding = Some(ArrayBinding {
            slot,
            sampler,
            free: Arc::clone(&self.bindless.array_slots),
        });
        Some(slot)
    }

    /// Registers `texture` in the combined-image-sampler table at its own slot,
    /// for `Bindings::textures`.
    ///
    /// Draws, dispatches and copies of this device are ordered on their own. Work on external
    /// queues and other devices needs caller sync.
    pub fn bind_texture(&self, texture: TextureHandle, sampler: SamplerHandle) -> Option<u32> {
        if texture.index() >= self.bindless.texture_capacity {
            return None;
        }
        let mut textures = self.textures.lock().unwrap();
        let tex = textures.get_mut(texture)?;
        // A 2D-array view is not a `sampler2D`; arrays go through `bind_texture_array`.
        if tex.array_view || !tex.usage.contains(vk::ImageUsageFlags::SAMPLED) {
            return None;
        }
        let samplers = self.samplers.lock().unwrap();
        let vk_sampler = *samplers.get(sampler)?;
        // Validate both handles before using the cache: retired samplers and reused slots
        // must not make a stale descriptor look valid.
        if tex.bound_sampler == Some(sampler) {
            return Some(texture.index());
        }
        let info = vk::DescriptorImageInfo {
            sampler: vk_sampler,
            image_view: tex.view,
            image_layout: tex.resting,
        };
        let write = vk::WriteDescriptorSet {
            dst_set: self.bindless.set,
            dst_binding: SSBO_BINDING_TEXTURES,
            dst_array_element: texture.index(),
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            p_image_info: &info,
            ..Default::default()
        };
        unsafe {
            self.inner.device.update_descriptor_sets(&[write], &[]);
        }
        self.bindless.bound_textures.lock().unwrap()[texture.index() as usize] = true;
        tex.bound_sampler = Some(sampler);
        Some(texture.index())
    }

    pub(super) fn default_sampler(&self, format: Format) -> Result<SamplerHandle> {
        let linear = self.format_caps(format).filterable;
        let kept = &self.default_samplers[usize::from(linear)];
        if let Some(&sampler) = kept.get() {
            return Ok(sampler);
        }
        let made = self.create_sampler(if linear {
            SamplerDesc::default()
        } else {
            SamplerDesc::nearest()
        })?;
        let sampler = *kept.get_or_init(|| made);
        if sampler != made {
            // another thread was first
            self.destroy_sampler(made);
        }
        Ok(sampler)
    }

    /// Registers mip 0 of a new `STORAGE` texture in the storage-image table.
    fn bind_storage_texture(&self, texture: TextureHandle) -> Result<()> {
        if texture.index() >= self.bindless.storage_capacity {
            return Err(GpuError::Unsupported(format!(
                "the storage-image table holds {} textures",
                self.bindless.storage_capacity
            )));
        }
        let view = {
            let textures = self.textures.lock().unwrap();
            let tex = textures.get(texture).ok_or_else(stale_texture)?;
            if tex.storage_view == vk::ImageView::null() {
                tex.view
            } else {
                tex.storage_view
            }
        };
        let info = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: view,
            image_layout: vk::ImageLayout::GENERAL,
        };
        let write = vk::WriteDescriptorSet {
            dst_set: self.bindless.set,
            dst_binding: STORAGE_IMAGE_BINDING,
            dst_array_element: texture.index(),
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
            p_image_info: &info,
            ..Default::default()
        };
        unsafe { self.inner.device.update_descriptor_sets(&[write], &[]) };
        Ok(())
    }

    /// Destroys the level views of `texture` and frees their storage slots. Caller guarantees no
    /// in-flight work uses them. A stale handle is a no-op.
    pub(crate) fn release_storage_levels_impl(&self, texture: TextureHandle) -> Result<()> {
        let mut textures = self.textures.lock().unwrap();
        let Some(tex) = textures.get_mut(texture) else {
            return Ok(());
        };
        let views = take(&mut tex.level_views);
        if views.is_empty() {
            return Ok(());
        }
        let mut level_slots = self.bindless.level_slots.lock().unwrap();
        for level in views {
            self.stand_in.replace_level(&level);
            level_slots.release(level.slot);
            unsafe { self.inner.device.destroy_image_view(level.view, None) };
        }
        Ok(())
    }

    /// Destroys the level views of one array `layer` of `texture` and frees their slots. Caller
    /// guarantees no in-flight work uses them. A stale handle is a no-op.
    pub(crate) fn release_storage_layer_impl(
        &self,
        texture: TextureHandle,
        layer: u32,
    ) -> Result<()> {
        let mut textures = self.textures.lock().unwrap();
        let Some(tex) = textures.get_mut(texture) else {
            return Ok(());
        };
        let mut level_slots = self.bindless.level_slots.lock().unwrap();
        tex.level_views.retain(|level| {
            if level.layer != layer {
                return true;
            }
            self.stand_in.replace_level(level);
            level_slots.release(level.slot);
            unsafe { self.inner.device.destroy_image_view(level.view, None) };
            false
        });
        Ok(())
    }

    /// Storage-table slot for mip `level` of `texture`. Level 0 is the texture's own slot. Higher
    /// levels get a single-level view on first use, bound in a slot past the texture-index range.
    pub(crate) fn storage_level_impl(&self, texture: TextureHandle, level: u32) -> Result<u32> {
        self.storage_layer_level_impl(texture, 0, level)
    }

    /// As `storage_level_impl`, for one `layer` of an array: layer 0 of level 0 is the texture's
    /// own slot, every other pair a single-layer, single-level view.
    pub(crate) fn storage_layer_level_impl(
        &self,
        texture: TextureHandle,
        layer: u32,
        level: u32,
    ) -> Result<u32> {
        let mut textures = self.textures.lock().unwrap();
        let tex = textures
            .get_mut(texture)
            .ok_or_else(|| GpuError::Backend("storage_level: stale texture handle".to_string()))?;
        if !tex.usage.contains(vk::ImageUsageFlags::STORAGE) {
            return Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                resource: "texture",
                needed: "STORAGE",
            }));
        }
        if level >= tex.mip_levels {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                format!(
                    "mip level {level} out of range; the texture has {} levels",
                    tex.mip_levels
                ),
            )));
        }
        if layer >= tex.array_layers {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                format!(
                    "layer {layer} out of range; the texture has {} layers",
                    tex.array_layers
                ),
            )));
        }
        if level == 0 && layer == 0 {
            return Ok(texture.index());
        }
        if let Some(existing) = tex
            .level_views
            .iter()
            .find(|v| v.level == level && v.layer == layer)
        {
            return Ok(existing.slot);
        }
        let slot = self
            .bindless
            .level_slots
            .lock()
            .unwrap()
            .alloc(texture.index())
            .ok_or_else(|| {
                GpuError::Unsupported(format!(
                    "the storage-image table has no free level-view slot ({} in use)",
                    self.bindless.level_view_capacity
                ))
            })?;
        let view = unsafe {
            self.inner.device.create_image_view(
                &vk::ImageViewCreateInfo {
                    image: tex.image,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: tex.format,
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: level,
                        level_count: 1,
                        base_array_layer: layer,
                        layer_count: 1,
                    },
                    ..Default::default()
                },
                None,
            )
        };
        let view = match view {
            Ok(v) => v,
            Err(e) => {
                self.bindless.level_slots.lock().unwrap().release(slot);
                return Err(GpuError::Backend(format!("vkCreateImageView: {e}")));
            }
        };
        let info = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: view,
            image_layout: vk::ImageLayout::GENERAL,
        };
        let write = vk::WriteDescriptorSet {
            dst_set: self.bindless.set,
            dst_binding: STORAGE_IMAGE_BINDING,
            dst_array_element: slot,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
            p_image_info: &info,
            ..Default::default()
        };
        unsafe {
            self.inner.device.update_descriptor_sets(&[write], &[]);
        }
        tex.level_views.push(LevelView {
            level,
            layer,
            view,
            slot,
        });
        Ok(slot)
    }

    /// Register a `STORAGE` buffer in every SSBO table, at its slot index. Called
    /// by `create_buffer`.
    ///
    /// Buffers are untyped at the HAL, so each kernel reads through the table matching its ZSL
    /// element type: no bitcast.
    pub(super) fn bind_buffer_to_bindless(&self, slot: u32, buffer: vk::Buffer, size: u64) {
        debug_assert!(slot < self.bindless.buffer_capacity);
        let info = vk::DescriptorBufferInfo {
            buffer,
            offset: 0,
            range: if size == 0 { vk::WHOLE_SIZE } else { size },
        };
        let write_for = |dst_binding: u32| vk::WriteDescriptorSet {
            dst_set: self.bindless.set,
            dst_binding,
            dst_array_element: slot,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            p_buffer_info: &info,
            ..Default::default()
        };
        let mut writes = vec![
            write_for(SSBO_BINDING_F32),
            write_for(SSBO_BINDING_U32),
            write_for(SSBO_BINDING_I32),
        ];
        if self.bindless.u64_table {
            writes.push(write_for(SSBO_BINDING_U64));
        }
        unsafe {
            self.inner.device.update_descriptor_sets(&writes, &[]);
        }
    }

    pub(super) fn copy_texture_to_buffer_impl(
        &self,
        texture: TextureHandle,
        buffer: BufferHandle,
    ) -> Result<()> {
        self.flush_queued_writes()?;
        let (part, image_extent) = {
            let textures = self.textures.lock().unwrap();
            let tex = textures.get(texture).ok_or_else(stale_texture)?;
            (tex.part(0..1, 0..1), tex.level_extent(0))
        };
        let buffer = self.vk_buffer(buffer)?;
        let rules = self.inner.image_rules;
        self.queues.run(|dev, cmd| {
            let copy = vk::BufferImageCopy {
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: part.range.aspect_mask,
                    layer_count: 1,
                    ..Default::default()
                },
                image_extent,
                ..Default::default()
            };
            let begin = Batch::new(rules).image(part, At::Rest, At::CopyFrom);
            let end = Batch::new(rules).image(part, At::CopyFrom, At::Rest);
            unsafe {
                begin.record(dev, cmd);
                dev.cmd_copy_image_to_buffer(cmd, part.image, rules.copy_from, buffer, &[copy]);
                end.record(dev, cmd);
            }
            Ok(())
        })
    }

    /// Shared path for `upload_texture_data` (mip 0, layer 0) and `upload_texture_data_region`.
    pub(super) fn upload_texture_data_impl(
        &self,
        texture: TextureHandle,
        mip_level: u32,
        layer: u32,
        data: &[u8],
    ) -> Result<()> {
        let (part, extent) = {
            let textures = self.textures.lock().unwrap();
            let tex = textures.get(texture).ok_or_else(stale_texture)?;
            let part = tex.part(mip_level..mip_level + 1, layer..layer + 1);
            (part, tex.level_extent(mip_level))
        };
        let staging = self.create_buffer(BufferDesc {
            size: data.len() as u64,
            usage: BufferUsage::TRANSFER_SRC,
            memory: MemoryUsage::Upload,
        })?;
        let uploaded = self.upload_through(staging, part, extent, data);
        self.destroy_buffer(staging);
        uploaded
    }

    /// Copies `data` over all of `part`, one level of one layer.
    fn upload_through(
        &self,
        staging: BufferHandle,
        part: Part,
        extent: vk::Extent3D,
        data: &[u8],
    ) -> Result<()> {
        self.write_buffer(staging, 0, data)?;
        let staging = self.vk_buffer(staging)?;
        let rules = self.inner.image_rules;
        self.queues.run(|dev, cmd| {
            let copy = vk::BufferImageCopy {
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: part.range.aspect_mask,
                    mip_level: part.range.base_mip_level,
                    base_array_layer: part.range.base_array_layer,
                    layer_count: 1,
                },
                image_extent: extent,
                ..Default::default()
            };
            let begin = Batch::new(rules).image(part, At::Dropped, At::CopyTo);
            let end = Batch::new(rules).image(part, At::CopyTo, At::Rest);
            unsafe {
                begin.record(dev, cmd);
                dev.cmd_copy_buffer_to_image(cmd, staging, part.image, rules.copy_to, &[copy]);
                end.record(dev, cmd);
            }
            Ok(())
        })
    }

    /// Mip chain from the base level by sequential blits, each level half the last.
    pub(crate) fn generate_mipmaps_impl(&self, texture: TextureHandle) -> Result<()> {
        let (parts, extents, layers) = {
            let textures = self.textures.lock().unwrap();
            let tex = textures.get(texture).ok_or_else(stale_texture)?;
            let levels = 0..tex.mip_levels;
            let layers = tex.array_layers;
            let parts: Vec<_> = levels
                .clone()
                .map(|level| tex.part(level..level + 1, 0..layers))
                .collect();
            let extents: Vec<_> = levels.map(|level| tex.level_extent(level)).collect();
            (parts, extents, layers)
        };
        if parts.len() < 2 {
            return Ok(());
        }
        let side = |level: usize| {
            let vk::Extent3D {
                width,
                height,
                depth,
            } = extents[level];
            let layers = vk::ImageSubresourceLayers {
                aspect_mask: parts[level].range.aspect_mask,
                mip_level: level as u32,
                base_array_layer: 0,
                layer_count: layers,
            };
            let end = vk::Offset3D {
                x: width as i32,
                y: height as i32,
                z: depth as i32,
            };
            (layers, [vk::Offset3D::default(), end])
        };
        let rules = self.inner.image_rules;
        self.queues.run(|dev, cmd| {
            let below = parts[1..].iter();
            let mut batch = Batch::new(rules).image(parts[0], At::Rest, At::CopyFrom);
            batch = below.fold(batch, |all, &part| all.image(part, At::Dropped, At::CopyTo));
            for level in 1..parts.len() {
                let (src_subresource, src_offsets) = side(level - 1);
                let (dst_subresource, dst_offsets) = side(level);
                let blit = vk::ImageBlit {
                    src_subresource,
                    src_offsets,
                    dst_subresource,
                    dst_offsets,
                };
                let image = parts[0].image;
                unsafe {
                    batch.record(dev, cmd);
                    dev.cmd_blit_image(
                        cmd,
                        image,
                        rules.copy_from,
                        image,
                        rules.copy_to,
                        &[blit],
                        vk::Filter::LINEAR,
                    );
                }
                // the next level reads this one
                batch = Batch::new(rules).image(parts[level], At::CopyTo, At::CopyFrom);
            }
            let end = parts.iter().fold(Batch::new(rules), |all, &part| {
                all.image(part, At::CopyFrom, At::Rest)
            });
            unsafe {
                batch.record(dev, cmd);
                end.record(dev, cmd);
            }
            Ok(())
        })
    }
}
