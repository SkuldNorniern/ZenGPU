#[cfg(test)]
use std::env;

use super::*;
use crate::barrier::{ImageRules, UNIFIED_LAYOUTS_EXTENSION, UnifiedLayoutsFeatures};

impl VulkanDevice {
    pub(crate) fn create(
        shared: Arc<VulkanShared>,
        physical: vk::PhysicalDevice,
        req: DeviceRequest,
        extra_extensions: &[*const c_char],
        needs_graphics: bool,
    ) -> Result<Self> {
        let pipeline_cache_path = req.pipeline_cache_path.clone();
        let mut extensions = extra_extensions.to_vec();
        let available_extensions = unsafe {
            shared
                .instance
                .enumerate_device_extension_properties(physical)
        }
        .map_err(|e| GpuError::Backend(format!("enumerate device extensions: {e}")))?;
        let supports_extension = |name: &CStr| {
            available_extensions.iter().any(|extension| unsafe {
                CStr::from_ptr(extension.extension_name.as_ptr()) == name
            })
        };
        for &extension in extra_extensions {
            let name = unsafe { CStr::from_ptr(extension) };
            if !supports_extension(name) {
                return Err(GpuError::Backend(format!(
                    "required Vulkan device extension is unavailable: {}",
                    name.to_string_lossy()
                )));
            }
        }
        if supports_extension(khr::portability_subset::NAME) {
            extensions.push(khr::portability_subset::NAME.as_ptr());
        }
        if needs_graphics {
            if !supports_extension(khr::dynamic_rendering::NAME) {
                return Err(GpuError::Backend(
                    "GPU does not support VK_KHR_dynamic_rendering".to_string(),
                ));
            }
            extensions.push(khr::dynamic_rendering::NAME.as_ptr());
        }
        let shader_atomic_float_extension = supports_extension(ext::shader_atomic_float::NAME);

        let queue_family =
            queue_family(&shared.instance, physical, needs_graphics).ok_or_else(|| {
                let kind = if needs_graphics {
                    "graphics"
                } else {
                    "compute"
                };
                GpuError::Backend(format!("no {kind} queue family"))
            })?;
        let device_limits = physical_device_limits(&shared.instance, physical, queue_family);

        let mut supported_v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut supported_dynamic_rendering = vk::PhysicalDeviceDynamicRenderingFeatures::default();
        let mut supported_atomic_float = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
        let mut supported_subgroup_size =
            vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT::default();
        supported_v12.p_next = &mut supported_dynamic_rendering as *mut _ as *mut c_void;
        supported_dynamic_rendering.p_next = &mut supported_atomic_float as *mut _ as *mut c_void;
        supported_atomic_float.p_next = &mut supported_subgroup_size as *mut _ as *mut c_void;
        let mut supported_coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut supported_storage16 = vk::PhysicalDevice16BitStorageFeatures::default();
        let mut supported_wg_explicit =
            vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR::default();
        let mut supported_pipe_exec =
            vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
        supported_subgroup_size.p_next = &mut supported_coop as *mut _ as *mut c_void;
        supported_coop.p_next = &mut supported_storage16 as *mut _ as *mut c_void;
        supported_storage16.p_next = &mut supported_wg_explicit as *mut _ as *mut c_void;
        supported_wg_explicit.p_next = &mut supported_pipe_exec as *mut _ as *mut c_void;
        let mut supported_bf16 = cooperative::Bfloat16Features::default();
        let bf16_extension = supports_extension(cooperative::BFLOAT16_EXTENSION);
        if bf16_extension {
            supported_pipe_exec.p_next = &mut supported_bf16 as *mut _ as *mut c_void;
        }
        let mut supported_sync2 = vk::PhysicalDeviceSynchronization2Features::default();
        let sync2_extension = supports_extension(khr::synchronization2::NAME);
        if sync2_extension {
            supported_sync2.p_next = supported_v12.p_next;
            supported_v12.p_next = &mut supported_sync2 as *mut _ as *mut c_void;
        }
        let mut supported_layouts = UnifiedLayoutsFeatures::default();
        if supports_extension(UNIFIED_LAYOUTS_EXTENSION) {
            supported_layouts.p_next = supported_v12.p_next;
            supported_v12.p_next = &mut supported_layouts as *mut _ as *mut c_void;
        }
        let mut supported_features2 = vk::PhysicalDeviceFeatures2 {
            p_next: &mut supported_v12 as *mut _ as *mut c_void,
            ..Default::default()
        };
        unsafe {
            shared
                .instance
                .get_physical_device_features2(physical, &mut supported_features2);
        }

        // The extension requires the Vulkan 1.2 `drawIndirectCount` feature to be enabled too.
        let indirect_count = needs_graphics
            && supports_extension(khr::draw_indirect_count::NAME)
            && supported_v12.draw_indirect_count == vk::TRUE;
        if indirect_count {
            extensions.push(khr::draw_indirect_count::NAME.as_ptr());
        }
        let descriptor_indexing = supported_v12.shader_storage_buffer_array_non_uniform_indexing
            == vk::TRUE
            && supported_v12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
            && supported_v12.descriptor_binding_storage_buffer_update_after_bind == vk::TRUE
            && supported_v12.descriptor_binding_sampled_image_update_after_bind == vk::TRUE
            && supported_v12.descriptor_binding_partially_bound == vk::TRUE
            && supported_v12.runtime_descriptor_array == vk::TRUE;
        if !descriptor_indexing {
            return Err(GpuError::UnsupportedFeatures(Features::DESCRIPTOR_INDEXING));
        }
        if needs_graphics && supported_dynamic_rendering.dynamic_rendering != vk::TRUE {
            return Err(GpuError::Unsupported(
                "Vulkan dynamic rendering feature is unavailable".to_string(),
            ));
        }

        let mut available_features = Features::COMPUTE | Features::DESCRIPTOR_INDEXING;
        if needs_graphics {
            available_features |= Features::GRAPHICS;
        }
        let multi_draw_indirect = needs_graphics
            && supported_features2.features.multi_draw_indirect == vk::TRUE
            && supported_features2.features.draw_indirect_first_instance == vk::TRUE;
        if multi_draw_indirect {
            available_features |= Features::MULTI_DRAW_INDIRECT;
        }
        // a gpu count above one is many draws in one call
        if indirect_count && multi_draw_indirect {
            available_features |= Features::DRAW_INDIRECT_COUNT;
        }
        let sampler_minmax = supported_v12.sampler_filter_minmax == vk::TRUE;
        if sampler_minmax {
            available_features |= Features::SAMPLER_MINMAX;
        }
        let graphics_stores = needs_graphics
            && supported_features2.features.fragment_stores_and_atomics == vk::TRUE
            && supported_features2
                .features
                .vertex_pipeline_stores_and_atomics
                == vk::TRUE;
        if graphics_stores {
            available_features |= Features::GRAPHICS_STORES;
        }
        let atomic_u64 = supported_features2.features.shader_int64 == vk::TRUE
            && supported_v12.shader_buffer_int64_atomics == vk::TRUE;
        if atomic_u64 {
            available_features |= Features::ATOMIC_U64;
        }
        let float64 = supported_features2.features.shader_float64 == vk::TRUE;
        if float64 {
            available_features |= Features::FLOAT64;
        }
        let video = (req.required | req.optional)
            .contains(Features::VIDEO_DECODE)
            .then(|| video::Support::query(&shared.instance, physical, supports_extension))
            .flatten()
            // a queue of its own, with its own lock
            .filter(|video| video.family != queue_family);
        if let Some(video) = video {
            available_features |= Features::VIDEO_DECODE;
            extensions.extend(video.extensions().map(CStr::as_ptr));
        }
        let sharing = (req.required | req.optional).contains(Features::SHARED_IMAGES)
            && Sharing::EXTENSIONS.into_iter().all(supports_extension)
            && Sharing::supported(&shared.instance, physical);
        if sharing {
            available_features |= Features::SHARED_IMAGES;
            extensions.extend(Sharing::EXTENSIONS.map(CStr::as_ptr));
        }
        let sync2_supported = sync2_extension && supported_sync2.synchronization2 == vk::TRUE;
        // video turns the extension on by itself
        if sync2_supported && video.is_none() {
            extensions.push(khr::synchronization2::NAME.as_ptr());
        }
        let unified_layouts = supported_layouts.unified_image_layouts == vk::TRUE;
        #[cfg(test)]
        let unified_layouts = unified_layouts && env::var_os("ZENGPU_CLASSIC_LAYOUTS").is_none();
        if unified_layouts {
            extensions.push(UNIFIED_LAYOUTS_EXTENSION.as_ptr());
        }
        let missing_required = req.required.difference(available_features);
        if !missing_required.is_empty() {
            return Err(GpuError::UnsupportedFeatures(missing_required));
        }

        let shader_atomic_float = shader_atomic_float_extension
            && supported_atomic_float.shader_buffer_float32_atomic_add == vk::TRUE;
        if shader_atomic_float {
            extensions.push(ext::shader_atomic_float::NAME.as_ptr());
        }
        let budget_enabled = supports_extension(ext::memory_budget::NAME);
        if budget_enabled {
            extensions.push(ext::memory_budget::NAME.as_ptr());
        }
        let compute_subgroup_sizes = if supports_extension(ext::subgroup_size_control::NAME)
            && supported_subgroup_size.subgroup_size_control == vk::TRUE
        {
            let mut sizes = vk::PhysicalDeviceSubgroupSizeControlPropertiesEXT::default();
            let mut props = vk::PhysicalDeviceProperties2 {
                p_next: &mut sizes as *mut _ as *mut c_void,
                ..Default::default()
            };
            unsafe {
                shared
                    .instance
                    .get_physical_device_properties2(physical, &mut props)
            };
            sizes
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
                .then_some((sizes.min_subgroup_size, sizes.max_subgroup_size))
        } else {
            None
        };
        if compute_subgroup_sizes.is_some() {
            extensions.push(ext::subgroup_size_control::NAME.as_ptr());
        }

        let supported_features = supported_features2.features;
        let storage_images = supported_features.shader_storage_image_read_without_format
            == vk::TRUE
            && supported_features.shader_storage_image_write_without_format == vk::TRUE
            && supported_features.shader_storage_image_array_dynamic_indexing == vk::TRUE
            && supported_v12.descriptor_binding_storage_image_update_after_bind == vk::TRUE;
        let mut device_limits = device_limits;
        if !storage_images {
            device_limits.max_storage_textures = 0;
        }
        let on = |enabled: bool| if enabled { vk::TRUE } else { vk::FALSE };
        let dual_src_blend = needs_graphics && supported_features.dual_src_blend == vk::TRUE;
        // a blend per color target, as a scene's light and its motion vectors want
        let independent_blend = needs_graphics && supported_features.independent_blend == vk::TRUE;
        let fill_mode_non_solid =
            needs_graphics && supported_features.fill_mode_non_solid == vk::TRUE;
        let sampler_anisotropy =
            needs_graphics && supported_features.sampler_anisotropy == vk::TRUE;
        let max_sampler_anisotropy = unsafe {
            shared
                .instance
                .get_physical_device_properties(physical)
                .limits
                .max_sampler_anisotropy
        };
        let texture_compression_bc = supported_features.texture_compression_bc == vk::TRUE;
        let texture_compression_astc = supported_features.texture_compression_astc_ldr == vk::TRUE;

        let f16i8_supported = supported_storage16.storage_buffer16_bit_access == vk::TRUE
            && supported_v12.storage_buffer8_bit_access == vk::TRUE
            && supported_v12.shader_float16 == vk::TRUE
            && supported_v12.shader_int8 == vk::TRUE;
        // Cooperative matrix modules use the Vulkan memory model.
        let coop_supported = supports_extension(khr::cooperative_matrix::NAME)
            && supported_coop.cooperative_matrix == vk::TRUE
            && supported_v12.vulkan_memory_model == vk::TRUE
            && f16i8_supported;
        let coop_bf16 = coop_supported
            && bf16_extension
            && supported_bf16.shader_bfloat16_type == vk::TRUE
            && supported_bf16.shader_bfloat16_cooperative_matrix == vk::TRUE;
        if supported_v12.timeline_semaphore != vk::TRUE {
            return Err(GpuError::Unsupported(
                "vulkan: driver has no timeline semaphores".into(),
            ));
        }
        #[cfg(test)]
        let shared_only = SHARED_QUEUES_ONLY.load(Ordering::Acquire);
        #[cfg(not(test))]
        let shared_only = false;
        let families = unsafe {
            shared
                .instance
                .get_physical_device_queue_family_properties(physical)
        };
        let (dedicated_async, dedicated_transfer) = if shared_only {
            (None, None)
        } else {
            dedicated_families(&families, queue_family)
        };
        let async_family =
            dedicated_async.filter(|&family| video.is_none_or(|video| video.family != family));
        let mut queue_families = vec![queue_family];
        queue_families.extend(async_family);
        queue_families.extend(dedicated_transfer);
        let video_family = video.map(|video| video.family);
        queue_families.extend(video_family.filter(|family| !queue_families.contains(family)));
        let shared_families: Vec<u32> = [Some(queue_family), async_family]
            .into_iter()
            .flatten()
            .collect();
        let queue_priorities = [1.0_f32];
        let queue_infos: Vec<vk::DeviceQueueCreateInfo> = queue_families
            .iter()
            .map(|&family| vk::DeviceQueueCreateInfo {
                queue_family_index: family,
                queue_count: 1,
                p_queue_priorities: queue_priorities.as_ptr(),
                ..Default::default()
            })
            .collect();

        let robust = needs_graphics
            && supported_features.robust_buffer_access == vk::TRUE
            && robust_after_bind(&shared.instance, physical);

        let mut dynamic_rendering_feat = vk::PhysicalDeviceDynamicRenderingFeatures {
            dynamic_rendering: vk::TRUE,
            ..Default::default()
        };
        let mut atomic_float_feat = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT {
            shader_buffer_float32_atomic_add: vk::TRUE,
            ..Default::default()
        };
        if shader_atomic_float && needs_graphics {
            dynamic_rendering_feat.p_next = &mut atomic_float_feat as *mut _ as *mut c_void;
        }
        // slots are written while lists that do not read them are out
        let unused_while_pending =
            supported_v12.descriptor_binding_update_unused_while_pending == vk::TRUE;
        let mut vk12 = vk::PhysicalDeviceVulkan12Features {
            descriptor_binding_update_unused_while_pending: on(unused_while_pending),
            shader_storage_buffer_array_non_uniform_indexing: vk::TRUE,
            shader_sampled_image_array_non_uniform_indexing: vk::TRUE,
            descriptor_binding_storage_buffer_update_after_bind: vk::TRUE,
            descriptor_binding_sampled_image_update_after_bind: vk::TRUE,
            descriptor_binding_storage_image_update_after_bind: on(storage_images),
            descriptor_binding_partially_bound: vk::TRUE,
            runtime_descriptor_array: vk::TRUE,
            storage_buffer8_bit_access: on(f16i8_supported),
            shader_float16: on(f16i8_supported),
            shader_int8: on(f16i8_supported),
            vulkan_memory_model: on(coop_supported),
            vulkan_memory_model_device_scope: if coop_supported {
                supported_v12.vulkan_memory_model_device_scope
            } else {
                vk::FALSE
            },
            sampler_filter_minmax: on(sampler_minmax),
            shader_buffer_int64_atomics: on(atomic_u64),
            timeline_semaphore: vk::TRUE,
            draw_indirect_count: on(indirect_count),
            p_next: if needs_graphics {
                &mut dynamic_rendering_feat as *mut _ as *mut c_void
            } else if shader_atomic_float {
                &mut atomic_float_feat as *mut _ as *mut c_void
            } else {
                null_mut()
            },
            ..Default::default()
        };
        let mut features2 = vk::PhysicalDeviceFeatures2 {
            features: vk::PhysicalDeviceFeatures {
                // a bad index then reads zero, without it the whole device is lost
                robust_buffer_access: on(robust),
                shader_sampled_image_array_dynamic_indexing: vk::TRUE,
                shader_storage_image_array_dynamic_indexing: on(storage_images),
                shader_storage_image_read_without_format: on(storage_images),
                shader_storage_image_write_without_format: on(storage_images),
                dual_src_blend: if dual_src_blend { vk::TRUE } else { vk::FALSE },
                independent_blend: on(independent_blend),
                fill_mode_non_solid: if fill_mode_non_solid {
                    vk::TRUE
                } else {
                    vk::FALSE
                },
                sampler_anisotropy: if sampler_anisotropy {
                    vk::TRUE
                } else {
                    vk::FALSE
                },
                multi_draw_indirect: on(multi_draw_indirect),
                draw_indirect_first_instance: on(multi_draw_indirect),
                texture_compression_bc: on(texture_compression_bc),
                texture_compression_astc_ldr: on(texture_compression_astc),
                fragment_stores_and_atomics: on(graphics_stores),
                vertex_pipeline_stores_and_atomics: on(graphics_stores),
                shader_int64: on(atomic_u64),
                // 2-byte bf16 shared elements
                shader_int16: supported_features.shader_int16,
                shader_float64: on(float64),
                ..Default::default()
            },
            ..Default::default()
        };
        features2.p_next = &mut vk12 as *mut _ as *mut c_void;
        let mut subgroup_size_feat = vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT {
            subgroup_size_control: vk::TRUE,
            compute_full_subgroups: supported_subgroup_size.compute_full_subgroups,
            ..Default::default()
        };
        if compute_subgroup_sizes.is_some() {
            subgroup_size_feat.p_next = features2.p_next;
            features2.p_next = &mut subgroup_size_feat as *mut _ as *mut c_void;
        }
        let mut storage16_feat = vk::PhysicalDevice16BitStorageFeatures {
            storage_buffer16_bit_access: vk::TRUE,
            ..Default::default()
        };
        if f16i8_supported {
            storage16_feat.p_next = features2.p_next;
            features2.p_next = &mut storage16_feat as *mut _ as *mut c_void;
        }
        let mut coop_feat = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR {
            cooperative_matrix: vk::TRUE,
            ..Default::default()
        };
        let wg_explicit_supported = supports_extension(khr::workgroup_memory_explicit_layout::NAME)
            && supported_wg_explicit.workgroup_memory_explicit_layout == vk::TRUE;
        let pipe_exec_supported = supports_extension(khr::pipeline_executable_properties::NAME)
            && supported_pipe_exec.pipeline_executable_info == vk::TRUE;
        let mut pipe_exec_feat = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR {
            pipeline_executable_info: vk::TRUE,
            ..Default::default()
        };
        if pipe_exec_supported {
            extensions.push(khr::pipeline_executable_properties::NAME.as_ptr());
            pipe_exec_feat.p_next = features2.p_next;
            features2.p_next = &mut pipe_exec_feat as *mut _ as *mut c_void;
        }
        let mut wg_explicit_feat = vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR {
            workgroup_memory_explicit_layout: vk::TRUE,
            workgroup_memory_explicit_layout8_bit_access: supported_wg_explicit
                .workgroup_memory_explicit_layout8_bit_access,
            workgroup_memory_explicit_layout16_bit_access: supported_wg_explicit
                .workgroup_memory_explicit_layout16_bit_access,
            ..Default::default()
        };
        if wg_explicit_supported {
            extensions.push(khr::workgroup_memory_explicit_layout::NAME.as_ptr());
            wg_explicit_feat.p_next = features2.p_next;
            features2.p_next = &mut wg_explicit_feat as *mut _ as *mut c_void;
        }
        if coop_supported {
            extensions.push(khr::cooperative_matrix::NAME.as_ptr());
            coop_feat.p_next = features2.p_next;
            features2.p_next = &mut coop_feat as *mut _ as *mut c_void;
        }
        let mut bf16_feat = cooperative::Bfloat16Features {
            shader_bfloat16_type: vk::TRUE,
            shader_bfloat16_cooperative_matrix: vk::TRUE,
            ..Default::default()
        };
        if coop_bf16 {
            extensions.push(cooperative::BFLOAT16_EXTENSION.as_ptr());
            bf16_feat.p_next = features2.p_next;
            features2.p_next = &mut bf16_feat as *mut _ as *mut c_void;
        }

        let mut sync2_feat =
            vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true);
        if sync2_supported {
            sync2_feat.p_next = features2.p_next;
            features2.p_next = &mut sync2_feat as *mut _ as *mut c_void;
        }

        let mut layouts_feat = UnifiedLayoutsFeatures {
            unified_image_layouts: vk::TRUE,
            ..Default::default()
        };
        if unified_layouts {
            layouts_feat.p_next = features2.p_next;
            features2.p_next = &mut layouts_feat as *mut _ as *mut c_void;
        }

        let mut vp9_feat = video::Vp9Features::default();
        if video.is_some_and(video::Support::vp9) {
            vp9_feat.p_next = features2.p_next;
            features2.p_next = &mut vp9_feat as *mut _ as *mut c_void;
        }

        let mut supported_fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
        let fault_extension = supports_extension(ext::device_fault::NAME);
        if fault_extension {
            let mut asked = vk::PhysicalDeviceFeatures2::default().push_next(&mut supported_fault);
            unsafe {
                shared
                    .instance
                    .get_physical_device_features2(physical, &mut asked);
            }
        }
        let fault_supported = supported_fault.device_fault == vk::TRUE;
        let mut fault_feat = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
        if fault_supported {
            extensions.push(ext::device_fault::NAME.as_ptr());
            fault_feat.p_next = features2.p_next;
            features2.p_next = &mut fault_feat as *mut _ as *mut c_void;
        }
        let marker_supported = needs_graphics && supports_extension(amd::buffer_marker::NAME);
        if marker_supported {
            extensions.push(amd::buffer_marker::NAME.as_ptr());
        }
        let checkpoints_supported = !marker_supported
            && needs_graphics
            && supports_extension(nv::device_diagnostic_checkpoints::NAME);
        if checkpoints_supported {
            extensions.push(nv::device_diagnostic_checkpoints::NAME.as_ptr());
        }

        let device_create_info = vk::DeviceCreateInfo {
            p_next: &features2 as *const _ as *const c_void,
            queue_create_info_count: queue_infos.len() as u32,
            p_queue_create_infos: queue_infos.as_ptr(),
            enabled_extension_count: extensions.len() as u32,
            pp_enabled_extension_names: if extensions.is_empty() {
                null()
            } else {
                extensions.as_ptr()
            },
            p_enabled_features: null(),
            ..Default::default()
        };

        let device = unsafe {
            let _lifecycle = lifecycle();
            shared
                .instance
                .create_device(physical, &device_create_info, None)
                .map_err(|e| GpuError::Backend(format!("vkCreateDevice: {e}")))?
        };

        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let new_timeline = || {
            let mut kind = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
            unsafe { device.create_semaphore(&info, None) }
                .map_err(|e| map_vk_err("vkCreateSemaphore", e))
        };
        let timeline = new_timeline()?;
        let async_lane = async_family
            .map(|family| -> Result<AsyncLane> {
                Ok(AsyncLane {
                    queue: unsafe { device.get_device_queue(family, 0) },
                    lock: Mutex::new(()),
                    timeline: new_timeline()?,
                })
            })
            .transpose()?;
        let video_lane = video.map(|video| video::VideoLane::new(&shared, &device, video));
        let dynamic_rendering = khr::dynamic_rendering::Device::new(&shared.instance, &device);
        let sync2 =
            sync2_supported.then(|| khr::synchronization2::Device::new(&shared.instance, &device));
        let draw_indirect_count = indirect_count
            .then(|| khr::draw_indirect_count::Device::new(&shared.instance, &device));
        let memory_properties = unsafe {
            shared
                .instance
                .get_physical_device_memory_properties(physical)
        };

        let debug_utils = shared
            .debug_utils_enabled()
            .then(|| ext::debug_utils::Device::new(&shared.instance, &device));
        let mut marks = loss::Marks::default();
        if marker_supported {
            let marker = amd::buffer_marker::Device::new(&shared.instance, &device);
            // SAFETY: the extension is on, the memory is this device's
            marks.written = unsafe { loss::Written::new(marker, &device, &memory_properties) };
        }
        marks.checkpoints = checkpoints_supported
            .then(|| nv::device_diagnostic_checkpoints::Device::new(&shared.instance, &device));
        marks.fault =
            fault_supported.then(|| ext::device_fault::Device::new(&shared.instance, &device));
        let probe = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| map_vk_err("vkCreateFence", e))?;
        let depth24_stencil8 = pick_depth24_stencil8(&shared.instance, physical);
        let sharing = sharing.then(|| Sharing::new(&shared.instance, physical, &device));
        let inner = Arc::new(VulkanDeviceInner {
            shared,
            device,
            physical,
            memory_properties,
            budget_enabled,
            swapchain_enabled: extra_extensions
                .iter()
                .any(|&name| unsafe { CStr::from_ptr(name) == khr::swapchain::NAME }),
            queue_family,
            queue,
            queue_lock: Mutex::new(()),
            timeline,
            async_lane,
            video_lane,
            shared_families,
            lost: AtomicBool::new(false),
            probe,
            features: available_features,
            limits: device_limits,
            graphics: needs_graphics,
            image_rules: ImageRules::new(needs_graphics, unified_layouts),
            sharing,
            dual_src_blend,
            fill_mode_non_solid,
            sampler_anisotropy,
            multi_draw_indirect,
            max_sampler_anisotropy,
            texture_compression_bc,
            texture_compression_astc,
            depth24_stencil8,
            compute_subgroup_sizes,
            compute_full_subgroups: compute_subgroup_sizes.is_some()
                && supported_subgroup_size.compute_full_subgroups == vk::TRUE,
            coop_matrix: coop_supported,
            coop_bf16,
            pipeline_executable_info: pipe_exec_supported,
            dynamic_rendering,
            sync2,
            draw_indirect_count,
            debug_utils,
            marks,
        });

        let bindless = create_bindless(
            &inner.device,
            inner.limits,
            inner.features.contains(Features::ATOMIC_U64),
            unused_while_pending,
        )?;
        let tables = Tables {
            buffers: bindless.buffer_capacity,
            textures: bindless.texture_capacity,
            arrays: bindless.array_capacity,
            storage: bindless.storage_capacity + bindless.level_view_capacity,
            u64_table: bindless.u64_table,
        };
        let stand_in = StandIn::new(&inner, bindless.set, tables)?;
        let queues = Arc::new(Queues::new(&inner, async_family));
        let initial_cache_data =
            pipeline_cache_path
                .as_deref()
                .and_then(|path| match fs::read(path) {
                    Ok(data) if !data.is_empty() => Some(data),
                    Ok(_) => None,
                    Err(e) if e.kind() == ErrorKind::NotFound => None,
                    Err(e) => {
                        log::warn!(
                            "[zengpu-vulkan] failed to read pipeline cache {}: {e}",
                            path.display()
                        );
                        None
                    }
                });
        let cache_info = initial_cache_data
            .as_deref()
            .map_or_else(vk::PipelineCacheCreateInfo::default, |data| {
                vk::PipelineCacheCreateInfo::default().initial_data(data)
            });
        let pipeline_cache = match unsafe { inner.device.create_pipeline_cache(&cache_info, None) }
        {
            Ok(cache) => cache,
            Err(e) if initial_cache_data.is_some() => {
                log::warn!(
                    "[zengpu-vulkan] persisted pipeline cache was rejected ({e}); starting empty"
                );
                unsafe {
                    inner
                        .device
                        .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                }
                .map_err(|e| GpuError::Backend(format!("vkCreatePipelineCache: {e}")))?
            }
            Err(e) => return Err(GpuError::Backend(format!("vkCreatePipelineCache: {e}"))),
        };

        let read_pool = readback::ReadPool::new(Arc::clone(&inner));
        let device = Self {
            inner,
            buffers: Arc::new(Mutex::new(SlotMap::new())),
            textures: Arc::new(Mutex::new(SlotMap::new())),
            samplers: Mutex::new(SlotMap::new()),
            default_samplers: [const { OnceLock::new() }; 2],
            shaders: Mutex::new(SlotMap::new()),
            pipelines: Arc::new(Mutex::new(SlotMap::new())),
            frames: Arc::new(Mutex::new(SlotMap::new())),
            query_pools: Arc::new(Mutex::new(SlotMap::new())),
            bindless,
            stand_in,
            pipeline_cache,
            pipeline_cache_path,
            queues,
            read_pool,
            staging: Mutex::new(transfer::StagingRing::default()),
            queued: Mutex::new(transfer::QueuedWrites::default()),
            flushing: Mutex::new(()),
            image_memory: Mutex::default(),
            buffer_memory: Mutex::default(),
            write_waits: AtomicU64::new(0),
            transfer_slots: Mutex::new(None),
            video_decoders: Mutex::default(),
            shared_timelines: Mutex::default(),
        };
        device.queues.run(|_, cmd| {
            device.stand_in.record_clear(cmd);
            Ok(())
        })?;
        device.stand_in.fill();
        Ok(device)
    }

    pub(crate) fn new(
        shared: Arc<VulkanShared>,
        physical: vk::PhysicalDevice,
        req: DeviceRequest,
    ) -> Result<Self> {
        Self::create(shared, physical, req, &[], false)
    }

    pub(crate) fn new_headless_graphics(
        shared: Arc<VulkanShared>,
        physical: vk::PhysicalDevice,
        req: DeviceRequest,
    ) -> Result<Self> {
        Self::create(shared, physical, req, &[], true)
    }

    pub(crate) fn new_with_swapchain(
        shared: Arc<VulkanShared>,
        physical: vk::PhysicalDevice,
        req: DeviceRequest,
    ) -> Result<Self> {
        Self::create(
            shared,
            physical,
            req,
            &[khr::swapchain::NAME.as_ptr()],
            true,
        )
    }
}

/// Dedicated compute-without-graphics and transfer-only families, other than `main`.
pub(crate) fn dedicated_families(
    families: &[vk::QueueFamilyProperties],
    main: u32,
) -> (Option<u32>, Option<u32>) {
    let find = |wanted: &dyn Fn(vk::QueueFlags) -> bool| {
        families
            .iter()
            .enumerate()
            .find(|(i, f)| *i as u32 != main && wanted(f.queue_flags))
            .map(|(i, _)| i as u32)
    };
    let compute = find(&|flags| {
        flags.contains(vk::QueueFlags::COMPUTE) && !flags.intersects(vk::QueueFlags::GRAPHICS)
    });
    let transfer = find(&|flags| {
        flags.contains(vk::QueueFlags::TRANSFER)
            && !flags.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
    });
    (compute, transfer)
}

#[cfg(test)]
pub(super) static SHARED_QUEUES_ONLY: AtomicBool = AtomicBool::new(false);

/// Depth-stencil format for `Format::Depth24PlusStencil8`: first of D24S8, D32S8 usable as an
/// optimal-tiling depth attachment.
fn pick_depth24_stencil8(instance: &ash::Instance, physical: vk::PhysicalDevice) -> vk::Format {
    [
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D32_SFLOAT_S8_UINT,
    ]
    .into_iter()
    .find(|&format| {
        let props = unsafe { instance.get_physical_device_format_properties(physical, format) };
        props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
    })
    .unwrap_or(vk::Format::D24_UNORM_S8_UINT)
}

pub(crate) fn queue_family(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    needs_graphics: bool,
) -> Option<u32> {
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    let supports = |f: &vk::QueueFamilyProperties, flags| f.queue_flags.contains(flags);

    if needs_graphics {
        families
            .iter()
            .enumerate()
            .find(|(_, f)| supports(f, vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
            .or_else(|| {
                families
                    .iter()
                    .enumerate()
                    .find(|(_, f)| supports(f, vk::QueueFlags::GRAPHICS))
            })
            .map(|(i, _)| i as u32)
    } else {
        families
            .iter()
            .enumerate()
            .find(|(_, f)| {
                supports(f, vk::QueueFlags::COMPUTE) && !supports(f, vk::QueueFlags::GRAPHICS)
            })
            .or_else(|| {
                families
                    .iter()
                    .enumerate()
                    .find(|(_, f)| supports(f, vk::QueueFlags::COMPUTE))
            })
            .map(|(i, _)| i as u32)
    }
}

/// Descriptors here are written after they are bound, some devices can not check those.
fn robust_after_bind(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    let mut descriptor = vk::PhysicalDeviceDescriptorIndexingProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut descriptor);
    // SAFETY: a live instance and one of its devices, both structs outlive the call
    unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
    descriptor.robust_buffer_access_update_after_bind == vk::TRUE
}

pub(crate) fn physical_device_limits(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    queue_family: u32,
) -> DeviceLimits {
    let mut descriptor = vk::PhysicalDeviceDescriptorIndexingProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2 {
        p_next: &mut descriptor as *mut _ as *mut c_void,
        ..Default::default()
    };
    unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
    let limits = properties.properties.limits;
    let queues = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    let timestamp_supported = queues
        .get(queue_family as usize)
        .is_some_and(|queue| queue.timestamp_valid_bits > 0);
    let mut out = DeviceLimits::default();
    out.max_workgroup_size = limits.max_compute_work_group_size;
    out.max_workgroup_invocations = limits.max_compute_work_group_invocations;
    out.max_dispatch_size = limits.max_compute_work_group_count;
    out.max_storage_buffer_range = u64::from(limits.max_storage_buffer_range);
    out.max_push_constant_size = limits.max_push_constants_size;
    out.max_storage_buffers = descriptor
        .max_per_stage_descriptor_update_after_bind_storage_buffers
        .min(descriptor.max_descriptor_set_update_after_bind_storage_buffers);
    out.max_sampled_textures = descriptor
        .max_per_stage_descriptor_update_after_bind_sampled_images
        .min(descriptor.max_descriptor_set_update_after_bind_sampled_images);
    out.max_storage_textures = descriptor
        .max_per_stage_descriptor_update_after_bind_storage_images
        .min(descriptor.max_descriptor_set_update_after_bind_storage_images);
    out.max_update_after_bind_descriptors =
        descriptor.max_update_after_bind_descriptors_in_all_pools;
    out.max_texture_array_layers = limits.max_image_array_layers;
    out.max_memory_allocations = limits.max_memory_allocation_count;
    out.timestamp_supported = timestamp_supported;
    out.timestamp_period_ns = limits.timestamp_period;
    out
}
