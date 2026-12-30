//! Barrier builders. Sites give the stages they order and the resource when they know it.

use std::ffi::{CStr, c_void};
use std::ptr::null_mut;

use ash::{Device, vk};

/// Stages that may use a buffer after a write, with exact access. Graphics stages only when
/// `graphics`: a compute-only queue family rejects them (VUID-vkCmdPipelineBarrier-dstStageMask-06462).
pub(crate) fn buffer_users(graphics: bool) -> (vk::PipelineStageFlags, vk::AccessFlags) {
    let mut stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
    let mut access = vk::AccessFlags::SHADER_READ
        | vk::AccessFlags::SHADER_WRITE
        | vk::AccessFlags::UNIFORM_READ
        | vk::AccessFlags::TRANSFER_READ
        | vk::AccessFlags::TRANSFER_WRITE;
    if graphics {
        stages |= vk::PipelineStageFlags::DRAW_INDIRECT
            | vk::PipelineStageFlags::VERTEX_INPUT
            | vk::PipelineStageFlags::VERTEX_SHADER
            | vk::PipelineStageFlags::FRAGMENT_SHADER;
        access |= vk::AccessFlags::INDIRECT_COMMAND_READ
            | vk::AccessFlags::INDEX_READ
            | vk::AccessFlags::VERTEX_ATTRIBUTE_READ;
    }
    (stages, access)
}

/// Stages that may use an image after a write. Access stays broad because layouts vary.
pub(crate) fn image_users(graphics: bool) -> (vk::PipelineStageFlags, vk::AccessFlags) {
    let mut stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
    if graphics {
        stages |= vk::PipelineStageFlags::VERTEX_SHADER
            | vk::PipelineStageFlags::FRAGMENT_SHADER
            | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
            | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;
    }
    (
        stages,
        vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
    )
}

/// Buffer barrier for `offset..offset + size` of `buffer`.
pub(crate) fn buffer(
    buffer: vk::Buffer,
    offset: u64,
    size: u64,
    src: vk::AccessFlags,
    dst: vk::AccessFlags,
) -> vk::BufferMemoryBarrier<'static> {
    vk::BufferMemoryBarrier {
        src_access_mask: src,
        dst_access_mask: dst,
        src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        buffer,
        offset,
        size,
        ..Default::default()
    }
}

/// Orders a transfer write of `offset..offset + size` after all earlier work on the queue. What
/// used the range before is unknown here, so the source stays broad.
pub(crate) fn before_write(
    dev: &Device,
    cmd: vk::CommandBuffer,
    dst: vk::Buffer,
    offset: u64,
    size: u64,
) {
    let range = buffer(
        dst,
        offset,
        size,
        vk::AccessFlags::MEMORY_WRITE,
        vk::AccessFlags::TRANSFER_WRITE,
    );
    // SAFETY: callers pass the command buffer they are recording.
    unsafe {
        submit(
            dev,
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::TRANSFER,
            &[],
            &[range],
            &[],
        );
    }
}

/// Image barrier for one subresource, with a layout change.
pub(crate) fn image(
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    (old_layout, new_layout): (vk::ImageLayout, vk::ImageLayout),
    src: vk::AccessFlags,
    dst: vk::AccessFlags,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier {
        old_layout,
        new_layout,
        src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        image,
        subresource_range: range,
        src_access_mask: src,
        dst_access_mask: dst,
        ..Default::default()
    }
}

/// Part of an image and the layout it rests in: every piece of work finds it there, and leaves it
/// there.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Part {
    pub image: vk::Image,
    pub range: vk::ImageSubresourceRange,
    pub rest: vk::ImageLayout,
}

/// What a command buffer does with a part at one point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum At {
    /// Between pieces of work: any of them may come before or after.
    Rest,
    /// As `Rest`, but the texels are not kept. Only to move away from.
    Dropped,
    CopyFrom,
    CopyTo,
}

// `VK_KHR_unified_image_layouts`, newer than ash
pub(crate) const UNIFIED_LAYOUTS_EXTENSION: &CStr = c"VK_KHR_unified_image_layouts";

/// `VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR`
#[repr(C)]
pub(crate) struct UnifiedLayoutsFeatures {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub unified_image_layouts: vk::Bool32,
    pub unified_image_layouts_video: vk::Bool32,
}

impl Default for UnifiedLayoutsFeatures {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(1_000_527_000),
            p_next: null_mut(),
            unified_image_layouts: vk::FALSE,
            unified_image_layouts_video: vk::FALSE,
        }
    }
}

/// How the device wants images: the layout for each use, and who uses them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ImageRules {
    /// As for [`buffer_users`].
    pub graphics: bool,
    sampled: vk::ImageLayout,
    pub color: vk::ImageLayout,
    pub depth: vk::ImageLayout,
    pub copy_from: vk::ImageLayout,
    pub copy_to: vk::ImageLayout,
}

impl ImageRules {
    /// `unified`: the device is as fast with every image in `GENERAL`
    /// (`VK_KHR_unified_image_layouts`), so they stay there.
    pub(crate) fn new(graphics: bool, unified: bool) -> Self {
        use vk::ImageLayout as Layout;
        let pick = |layout| if unified { Layout::GENERAL } else { layout };
        Self {
            graphics,
            sampled: pick(Layout::SHADER_READ_ONLY_OPTIMAL),
            color: pick(Layout::COLOR_ATTACHMENT_OPTIMAL),
            depth: pick(Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            copy_from: pick(Layout::TRANSFER_SRC_OPTIMAL),
            copy_to: pick(Layout::TRANSFER_DST_OPTIMAL),
        }
    }

    /// The layout images of `usage` rest in: the one shaders find them in, or else the one of the
    /// only thing left to do with them. `parts`: they have several levels or layers.
    pub(crate) fn rest(&self, usage: vk::ImageUsageFlags, parts: bool) -> vk::ImageLayout {
        use vk::ImageUsageFlags as Usage;
        let drawn = Usage::COLOR_ATTACHMENT | Usage::DEPTH_STENCIL_ATTACHMENT;
        if usage.contains(Usage::STORAGE)
            || (parts && usage.contains(Usage::SAMPLED) && usage.intersects(drawn))
        {
            // written by some while others sample, and a descriptor names one layout for all parts
            vk::ImageLayout::GENERAL
        } else if usage.contains(Usage::SAMPLED) {
            self.sampled
        } else if usage.contains(Usage::COLOR_ATTACHMENT) {
            self.color
        } else if usage.contains(Usage::DEPTH_STENCIL_ATTACHMENT) {
            self.depth
        } else {
            vk::ImageLayout::GENERAL
        }
    }

    /// Everyone who may use an image between two pieces of work.
    fn users(&self) -> (vk::PipelineStageFlags, vk::AccessFlags) {
        image_users(self.graphics)
    }
}

/// Barriers for one point of a command buffer, recorded in one call.
pub(crate) struct Batch {
    rules: ImageRules,
    stages: [vk::PipelineStageFlags; 2],
    images: Vec<vk::ImageMemoryBarrier<'static>>,
    buffers: Vec<vk::BufferMemoryBarrier<'static>>,
}

impl Batch {
    pub(crate) fn new(rules: ImageRules) -> Self {
        Self {
            rules,
            stages: [vk::PipelineStageFlags::empty(); 2],
            images: Vec::new(),
            buffers: Vec::new(),
        }
    }

    /// Moves `part` from one use to the next.
    pub(crate) fn image(mut self, part: Part, from: At, to: At) -> Self {
        use vk::{AccessFlags as Access, PipelineStageFlags as Stage};
        let copy = Stage::TRANSFER;
        let (old, before, wrote) = match from {
            At::Rest => (part.rest, Stage::ALL_COMMANDS, Access::MEMORY_WRITE),
            At::Dropped => (
                vk::ImageLayout::UNDEFINED,
                Stage::ALL_COMMANDS,
                Access::MEMORY_WRITE,
            ),
            At::CopyFrom => (self.rules.copy_from, copy, Access::empty()),
            At::CopyTo => (self.rules.copy_to, copy, Access::TRANSFER_WRITE),
        };
        let (new, after, sees) = match to {
            At::Rest | At::Dropped => {
                let (users, access) = self.rules.users();
                (part.rest, users, access)
            }
            At::CopyFrom => (self.rules.copy_from, copy, Access::TRANSFER_READ),
            At::CopyTo => (self.rules.copy_to, copy, Access::TRANSFER_WRITE),
        };
        self.stages[0] |= before;
        self.stages[1] |= after;
        self.images
            .push(image(part.image, part.range, (old, new), wrote, sees));
        self
    }

    /// Adds a buffer range and the stages it is between.
    pub(crate) fn buffer(
        mut self,
        range: vk::BufferMemoryBarrier<'static>,
        before: vk::PipelineStageFlags,
        after: vk::PipelineStageFlags,
    ) -> Self {
        self.stages[0] |= before;
        self.stages[1] |= after;
        self.buffers.push(range);
        self
    }

    /// # Safety
    /// `cmd` must be recording on `dev`, outside a render pass.
    pub(crate) unsafe fn record(&self, dev: &Device, cmd: vk::CommandBuffer) {
        if self.images.is_empty() && self.buffers.is_empty() {
            return;
        }
        let [before, after] = self.stages;
        unsafe { submit(dev, cmd, before, after, &[], &self.buffers, &self.images) };
    }
}

/// Records one barrier call with the given stages and barriers.
///
/// # Safety
/// `cmd` must be recording on `dev`.
pub(crate) unsafe fn submit(
    dev: &Device,
    cmd: vk::CommandBuffer,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    memory: &[vk::MemoryBarrier<'_>],
    buffers: &[vk::BufferMemoryBarrier<'_>],
    images: &[vk::ImageMemoryBarrier<'_>],
) {
    unsafe {
        dev.cmd_pipeline_barrier(
            cmd,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            memory,
            buffers,
            images,
        );
    }
}
