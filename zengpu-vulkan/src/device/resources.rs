use std::mem::take;

use super::*;

impl VulkanDevice {
    /// `pending` collects `STORAGE` textures whose setup the caller finishes with one
    /// `init_storage_textures`; `None` finishes it here.
    pub(super) fn create_texture_with(
        &self,
        desc: TextureDesc,
        pending: Option<&mut Vec<TextureHandle>>,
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
            if desc.usage.contains(TextureUsage::RENDER_TARGET)
                || desc.usage.contains(TextureUsage::DEPTH_STENCIL)
            {
                return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                    "a STORAGE texture cannot also be drawn into".into(),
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
        let image = unsafe {
            self.inner
                .device
                .create_image(&image_info, None)
                .map_err(|e| GpuError::Backend(format!("vkCreateImage: {e}")))?
        };
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut requirements = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        unsafe {
            self.inner.device.get_image_memory_requirements2(
                &vk::ImageMemoryRequirementsInfo2::default().image(image),
                &mut requirements,
            );
        }
        let mem_reqs = requirements.memory_requirements;
        let Some(type_index) = self.find_memory_type(
            mem_reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) else {
            unsafe { self.inner.device.destroy_image(image, None) };
            return Err(GpuError::OutOfMemory(MemoryUsage::GpuOnly));
        };
        let allocation = match self.image_memory.lock().unwrap().allocate(
            &self.inner.device,
            image,
            mem_reqs,
            type_index,
            dedicated.requires_dedicated_allocation == vk::TRUE
                || dedicated.prefers_dedicated_allocation == vk::TRUE,
        ) {
            Ok(allocation) => allocation,
            Err(error) => {
                unsafe { self.inner.device.destroy_image(image, None) };
                return Err(error);
            }
        };
        if let Err(e) = unsafe {
            self.inner
                .device
                .bind_image_memory(image, allocation.memory(), allocation.offset())
        } {
            unsafe { self.inner.device.destroy_image(image, None) };
            return Err(GpuError::Backend(format!("vkBindImageMemory: {e}")));
        }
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
        let handle = self.textures.lock().unwrap().insert(VulkanTexture {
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
            ready: vec![0; array_layers as usize],
            resting: VulkanTexture::resting_layout(usage),
            storage_view,
            level_views: Vec::new(),
            bound_sampler: None,
            array_binding: None,
            array_view: view_type == vk::ImageViewType::TYPE_2D_ARRAY,
        });
        if desc.dimension == TexDim::D2
            && array_layers > 1
            && !depth_stencil
            && !storage
            && let Err(e) = self.init_array_layers(handle)
        {
            self.destroy_texture(handle);
            return Err(e);
        }
        if storage {
            match pending {
                Some(pending) => pending.push(handle),
                None => {
                    if let Err(e) = self.init_storage_textures(&[handle]) {
                        self.destroy_texture(handle);
                        return Err(e);
                    }
                }
            }
        }
        Ok(handle)
    }

    /// Moves every layer and mip of a new colour array to its resting layout with one submission,
    /// so an unwritten layer is a valid sampling target. Contents start undefined.
    fn init_array_layers(&self, texture: TextureHandle) -> Result<()> {
        let (image, resting, mips, layers) = {
            let textures = self.textures.lock().unwrap();
            let tex = textures.get(texture).ok_or_else(|| {
                GpuError::Backend("init_array_layers: stale texture handle".to_string())
            })?;
            (tex.image, tex.resting, tex.mip_levels, tex.array_layers)
        };
        let (initialization, _) = self.one_shot_submit_tracked(&[], |dev, cmd| {
            let to_resting = vk::ImageMemoryBarrier {
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: resting,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                image,
                subresource_range: vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: mips,
                    base_array_layer: 0,
                    layer_count: layers,
                },
                src_access_mask: vk::AccessFlags::empty(),
                dst_access_mask: vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                ..Default::default()
            };
            unsafe {
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_resting],
                );
            }
            Ok(())
        })?;
        // Same queue as every later use: no host wait.
        drop(initialization);
        if let Some(tex) = self.textures.lock().unwrap().get_mut(texture) {
            for layer in 0..layers {
                for mip in 0..mips {
                    tex.mark_ready(mip, layer);
                }
            }
        }
        Ok(())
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
    ///
    /// Every layer is in the layout the descriptor declares, written or not, so sampling an
    /// unwritten layer reads undefined texels rather than breaking the layout rules.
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
        // a `STORAGE` array rests in `GENERAL`, which the descriptor then declares
        if !tex.array_view
            || !tex.usage.contains(vk::ImageUsageFlags::SAMPLED)
            || (tex.resting != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                && !tex.usage.contains(vk::ImageUsageFlags::STORAGE))
        {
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
    /// The image must be in the layout the descriptor declares (`SHADER_READ_ONLY_OPTIMAL`,
    /// or `GENERAL` for `STORAGE`) when sampled: after `upload_texture_data`, or a render
    /// pass with `sample_after`.
    ///
    /// Readiness covers same-device, same-queue ordering only. There is no cross-submission
    /// semaphore: external queues and other devices need caller sync.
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

    /// Shader stages an upload hands its texels to: compute, plus fragment when the queue draws.
    fn shader_stages(&self) -> vk::PipelineStageFlags {
        if self.inner.graphics {
            vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::COMPUTE_SHADER
        } else {
            vk::PipelineStageFlags::COMPUTE_SHADER
        }
    }

    /// Moves new `STORAGE` textures to `GENERAL` (where they stay) with one submission, and
    /// registers their mip 0 in the storage-image table. Contents start undefined.
    pub(super) fn init_storage_textures(&self, new: &[TextureHandle]) -> Result<()> {
        if new.is_empty() {
            return Ok(());
        }
        let mut targets = Vec::with_capacity(new.len());
        {
            let textures = self.textures.lock().unwrap();
            for &texture in new {
                if texture.index() >= self.bindless.storage_capacity {
                    return Err(GpuError::Unsupported(format!(
                        "the storage-image table holds {} textures",
                        self.bindless.storage_capacity
                    )));
                }
                let tex = textures.get(texture).ok_or_else(|| {
                    GpuError::Backend("init_storage_textures: stale texture handle".to_string())
                })?;
                let view = if tex.storage_view == vk::ImageView::null() {
                    tex.view
                } else {
                    tex.storage_view
                };
                targets.push((texture, tex.image, view, tex.mip_levels, tex.array_layers));
            }
        }
        let (initialization, _) = self.one_shot_submit_tracked(&[], |dev, cmd| {
            let to_general: Vec<_> = targets
                .iter()
                .map(|&(_, image, _, levels, layers)| vk::ImageMemoryBarrier {
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::GENERAL,
                    src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                    image,
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: levels,
                        base_array_layer: 0,
                        layer_count: layers,
                    },
                    src_access_mask: vk::AccessFlags::empty(),
                    dst_access_mask: vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                    ..Default::default()
                })
                .collect();
            unsafe {
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_general,
                );
            }
            Ok(())
        })?;
        // Later uploads and kernels use the same queue. Keep the transition alive
        // through the submission's orphan tracking instead of waiting on the host.
        drop(initialization);
        let infos: Vec<_> = targets
            .iter()
            .map(|&(_, _, view, ..)| vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: view,
                image_layout: vk::ImageLayout::GENERAL,
            })
            .collect();
        let writes: Vec<_> = targets
            .iter()
            .zip(&infos)
            .map(|(&(texture, ..), info)| vk::WriteDescriptorSet {
                dst_set: self.bindless.set,
                dst_binding: STORAGE_IMAGE_BINDING,
                dst_array_element: texture.index(),
                descriptor_count: 1,
                descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
                p_image_info: info,
                ..Default::default()
            })
            .collect();
        unsafe {
            self.inner.device.update_descriptor_sets(&writes, &[]);
        }
        let mut textures = self.textures.lock().unwrap();
        for &(texture, _, _, levels, layers) in &targets {
            if let Some(tex) = textures.get_mut(texture) {
                for layer in 0..layers {
                    for mip in 0..levels {
                        tex.mark_ready(mip, layer);
                    }
                }
            }
        }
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

    /// Copies the offscreen image into a host-visible buffer. Call after `submit_and_wait`.
    pub fn copy_offscreen_to_buffer(
        &self,
        offscreen: &OffscreenTarget,
        buffer: BufferHandle,
    ) -> Result<()> {
        GpuDevice::copy_texture_to_buffer(self, offscreen.texture_handle(), buffer)
    }

    pub(super) fn copy_texture_to_buffer_impl(
        &self,
        texture: TextureHandle,
        buffer: BufferHandle,
    ) -> Result<()> {
        self.flush_queued_writes()?;
        let (image, extent, resting) = {
            let textures = self.textures.lock().unwrap();
            let tex = textures.get(texture).ok_or_else(|| {
                GpuError::Backend("copy_texture_to_buffer: stale texture handle".to_string())
            })?;
            (tex.image, tex.extent, tex.resting)
        };
        // a color target not sampled after its pass stays in attachment layout, the rest rest
        let layout = self
            .render_targets
            .lock()
            .unwrap()
            .values()
            .find(|rt| rt.texture == Some(texture))
            .map_or(resting, |rt| rt.layout);
        let vk_buffer = {
            let buffers = self.buffers.lock().unwrap();
            buffers.get(buffer).map(|b| b.buffer).ok_or_else(|| {
                GpuError::Backend("copy_texture_to_buffer: stale buffer handle".to_string())
            })?
        };
        // a target never drawn has nothing to keep, it goes back to rest
        let back = if layout == vk::ImageLayout::UNDEFINED {
            resting
        } else {
            layout
        };
        self.one_shot_submit(|dev, cmd| {
            let to_transfer = vk::ImageMemoryBarrier {
                old_layout: layout,
                new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                src_access_mask: vk::AccessFlags::MEMORY_WRITE,
                dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                image,
                subresource_range: COLOR_SUBRESOURCE,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                ..Default::default()
            };
            unsafe {
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_transfer],
                );
                dev.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk_buffer,
                    &[vk::BufferImageCopy {
                        buffer_offset: 0,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                        image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                        image_extent: vk::Extent3D {
                            width: extent.width,
                            height: extent.height,
                            depth: 1,
                        },
                    }],
                );
            }
            let to_back = vk::ImageMemoryBarrier {
                old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                new_layout: back,
                src_access_mask: vk::AccessFlags::TRANSFER_READ,
                dst_access_mask: vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                image,
                subresource_range: COLOR_SUBRESOURCE,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                ..Default::default()
            };
            unsafe {
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_back],
                );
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
        let (image, extent, depth) = {
            let textures = self.textures.lock().unwrap();
            let tex = textures.get(texture).ok_or_else(|| {
                GpuError::Backend("upload_texture_data: stale texture handle".to_string())
            })?;
            ((tex.image, tex.resting), tex.extent, tex.depth)
        };
        let mip_width = (extent.width >> mip_level).max(1);
        let mip_height = (extent.height >> mip_level).max(1);
        let mip_depth = (depth >> mip_level).max(1);

        let staging = self.create_buffer(zengpu_hal::BufferDesc {
            size: data.len() as u64,
            usage: zengpu_hal::BufferUsage::TRANSFER_SRC,
            memory: MemoryUsage::Upload,
        })?;
        let uploaded = self.upload_through(
            staging,
            image,
            mip_level,
            layer,
            data,
            [mip_width, mip_height, mip_depth],
        );
        self.destroy_buffer(staging);
        uploaded?;
        if let Some(tex) = self.textures.lock().unwrap().get_mut(texture) {
            tex.mark_ready(mip_level, layer);
        }
        Ok(())
    }

    /// Copies `data` into one mip and layer of `image`. The image is left ready for sampling.
    fn upload_through(
        &self,
        staging: BufferHandle,
        (image, resting): (vk::Image, vk::ImageLayout),
        mip_level: u32,
        layer: u32,
        data: &[u8],
        [mip_width, mip_height, mip_depth]: [u32; 3],
    ) -> Result<()> {
        self.write_buffer(staging, 0, data)?;

        let staging_vk = {
            let buffers = self.buffers.lock().unwrap();
            buffers.get(staging).map(|b| b.buffer).ok_or_else(|| {
                GpuError::Backend("upload_texture_data: staging buffer vanished".to_string())
            })?
        };

        let shader_stages = self.shader_stages();
        self.one_shot_submit(|dev, cmd| {
            let to_transfer = vk::ImageMemoryBarrier {
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                image,
                subresource_range: vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: mip_level,
                    level_count: 1,
                    base_array_layer: layer,
                    layer_count: 1,
                },
                src_access_mask: vk::AccessFlags::empty(),
                dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                ..Default::default()
            };
            unsafe {
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_transfer],
                );
                dev.cmd_copy_buffer_to_image(
                    cmd,
                    staging_vk,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::BufferImageCopy {
                        buffer_offset: 0,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level,
                            base_array_layer: layer,
                            layer_count: 1,
                        },
                        image_offset: vk::Offset3D::default(),
                        image_extent: vk::Extent3D {
                            width: mip_width,
                            height: mip_height,
                            depth: mip_depth,
                        },
                    }],
                );
            }
            let to_shader = vk::ImageMemoryBarrier {
                old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                new_layout: resting,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                image,
                subresource_range: vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: mip_level,
                    level_count: 1,
                    base_array_layer: layer,
                    layer_count: 1,
                },
                src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                dst_access_mask: vk::AccessFlags::SHADER_READ,
                ..Default::default()
            };
            unsafe {
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    shader_stages,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_shader],
                );
            }
            Ok(())
        })
    }

    /// Mip chain from the base level by sequential blits, each level half the last.
    pub(crate) fn generate_mipmaps_impl(&self, texture: TextureHandle) -> Result<()> {
        let (image, extent, depth, mip_levels, array_layers, resting, written) = {
            let textures = self.textures.lock().unwrap();
            let tex = textures.get(texture).ok_or_else(|| {
                GpuError::Backend("generate_mipmaps: stale texture handle".to_string())
            })?;
            let written = (0..tex.array_layers).all(|layer| tex.is_ready(0, layer));
            (
                tex.image,
                tex.extent,
                tex.depth,
                tex.mip_levels,
                tex.array_layers,
                tex.resting,
                written,
            )
        };
        if mip_levels < 2 {
            return Ok(());
        }

        let shader_stages = self.shader_stages();
        self.one_shot_submit(|dev, cmd| {
            let mut mip_width = extent.width as i32;
            let mut mip_height = extent.height as i32;
            let mut mip_depth = depth as i32;

            for level in 0..mip_levels - 1 {
                let next_width = (mip_width / 2).max(1);
                let next_height = (mip_height / 2).max(1);
                let next_depth = (mip_depth / 2).max(1);

                let first = match written {
                    true => resting,
                    false => vk::ImageLayout::UNDEFINED,
                };
                let to_src = vk::ImageMemoryBarrier {
                    old_layout: match level {
                        0 => first,
                        _ => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    },
                    new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                    image,
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: level,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: array_layers,
                    },
                    // the previous blit wrote this level
                    src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                    dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                    ..Default::default()
                };
                let dst_to_transfer = vk::ImageMemoryBarrier {
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                    image,
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: level + 1,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: array_layers,
                    },
                    src_access_mask: vk::AccessFlags::empty(),
                    dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                    ..Default::default()
                };
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[to_src, dst_to_transfer],
                    );
                    dev.cmd_blit_image(
                        cmd,
                        image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[vk::ImageBlit {
                            src_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: level,
                                base_array_layer: 0,
                                layer_count: array_layers,
                            },
                            src_offsets: [
                                vk::Offset3D::default(),
                                vk::Offset3D {
                                    x: mip_width,
                                    y: mip_height,
                                    z: mip_depth,
                                },
                            ],
                            dst_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: level + 1,
                                base_array_layer: 0,
                                layer_count: array_layers,
                            },
                            dst_offsets: [
                                vk::Offset3D::default(),
                                vk::Offset3D {
                                    x: next_width,
                                    y: next_height,
                                    z: next_depth,
                                },
                            ],
                        }],
                        vk::Filter::LINEAR,
                    );
                }
                let src_to_shader = vk::ImageMemoryBarrier {
                    old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    new_layout: resting,
                    src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                    image,
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: level,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: array_layers,
                    },
                    src_access_mask: vk::AccessFlags::TRANSFER_READ,
                    dst_access_mask: vk::AccessFlags::SHADER_READ,
                    ..Default::default()
                };
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        shader_stages,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[src_to_shader],
                    );
                }

                mip_width = next_width;
                mip_height = next_height;
                mip_depth = next_depth;
            }

            let last_to_shader = vk::ImageMemoryBarrier {
                old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                new_layout: resting,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                image,
                subresource_range: vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: mip_levels - 1,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: array_layers,
                },
                src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                dst_access_mask: vk::AccessFlags::SHADER_READ,
                ..Default::default()
            };
            unsafe {
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    shader_stages,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[last_to_shader],
                );
            }
            Ok(())
        })?;
        if let Some(tex) = self.textures.lock().unwrap().get_mut(texture) {
            for layer in 0..array_layers {
                for mip in 0..mip_levels {
                    tex.mark_ready(mip, layer);
                }
            }
        }
        Ok(())
    }
}
