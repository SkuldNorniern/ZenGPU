//! Compressed pictures on their way to the video queue, each with its command buffer.

use super::*;

/// Pictures that may wait for the queue at a time.
const COUNT: usize = 3;
const START_CODE: [u8; 3] = [0, 0, 1];
const MIN_BYTES: u64 = 64 << 10;

/// One compressed picture.
pub(super) struct Upload {
    pub(super) cmd: vk::CommandBuffer,
    pub(super) buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    capacity: u64,
    /// The profile the buffer is for.
    profile: u8,
    /// The bytes to read, padded as the driver wants.
    pub(super) range: u64,
    /// Where each slice starts.
    pub(super) offsets: Vec<u32>,
    /// The timeline value after which it is free again.
    pub(super) done: u64,
}

// SAFETY: the mapping belongs to the upload, which its decoder's lock guards.
unsafe impl Send for Upload {}

/// Uploads used in turn.
pub(super) struct Uploads {
    pool: vk::CommandPool,
    all: Vec<Upload>,
    next: usize,
}

impl Uploads {
    pub(super) fn new(device: &VulkanDevice, lane: &VideoLane) -> Result<Self> {
        let dev = &device.inner.device;
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(lane.family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { dev.create_command_pool(&info, None) }
            .map_err(|e| map_vk_err("vkCreateCommandPool", e))?;
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(COUNT as u32);
        match unsafe { dev.allocate_command_buffers(&info) } {
            Ok(commands) => Ok(Self {
                pool,
                all: commands.into_iter().map(Upload::new).collect(),
                next: 0,
            }),
            Err(error) => {
                unsafe { dev.destroy_command_pool(pool, None) };
                Err(map_vk_err("vkAllocateCommandBuffers", error))
            }
        }
    }

    /// The upload to use next. The caller waits for its `done` before [`Upload::fill`].
    pub(super) fn next(&mut self) -> &mut Upload {
        self.next = (self.next + 1) % self.all.len();
        &mut self.all[self.next]
    }

    pub(super) fn destroy(self, device: &VulkanDevice) {
        for mut upload in self.all {
            upload.release(device);
        }
        unsafe { device.inner.device.destroy_command_pool(self.pool, None) };
    }
}

impl Upload {
    fn new(cmd: vk::CommandBuffer) -> Self {
        Self {
            cmd,
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            mapped: null_mut(),
            capacity: 0,
            profile: 0,
            range: 0,
            offsets: Vec::new(),
            done: 0,
        }
    }

    fn release(&mut self, device: &VulkanDevice) {
        let dev = &device.inner.device;
        unsafe {
            dev.destroy_buffer(self.buffer, None);
            dev.free_memory(self.memory, None);
        }
        *self = Self::new(self.cmd);
    }

    /// Puts `slices` in, each after a start code.
    pub(super) fn fill(
        &mut self,
        device: &VulkanDevice,
        session: &Session,
        slices: &[&[u8]],
    ) -> Result<()> {
        let len: usize = slices.iter().map(|s| s.len() + START_CODE.len()).sum();
        let range = (len as u64).next_multiple_of(session.caps.size_alignment);
        if u32::try_from(range).is_err() {
            return Err(GpuError::Video("H.264 picture too large".into()));
        }
        if range > self.capacity || self.profile != session.profile() {
            self.release(device);
            self.allocate(device, session, range.next_power_of_two().max(MIN_BYTES))?;
        }
        self.range = range;
        self.offsets.clear();
        // SAFETY: mapped for `capacity` bytes, of which `range` are used, and the GPU is done.
        let room = unsafe { from_raw_parts_mut(self.mapped, range as usize) };
        let mut at = 0;
        for slice in slices {
            self.offsets.push(at as u32);
            for part in [&START_CODE[..], slice] {
                room[at..at + part.len()].copy_from_slice(part);
                at += part.len();
            }
        }
        room[at..].fill(0);
        Ok(())
    }

    fn allocate(&mut self, device: &VulkanDevice, session: &Session, size: u64) -> Result<()> {
        let dev = &device.inner.device;
        self.buffer = with_profile(session.profile(), |profile| {
            let mut profiles = vk::VideoProfileListInfoKHR {
                profile_count: 1,
                p_profiles: profile,
                ..Default::default()
            };
            let info = vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::VIDEO_DECODE_SRC_KHR)
                .push_next(&mut profiles);
            unsafe { dev.create_buffer(&info, None) }
        })
        .map_err(|e| map_vk_err("vkCreateBuffer", e))?;
        let needs = unsafe { dev.get_buffer_memory_requirements(self.buffer) };
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let kind = device
            .find_memory_type(needs.memory_type_bits, host)
            .ok_or(GpuError::OutOfMemory(MemoryUsage::Upload))?;
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(kind);
        unsafe {
            self.memory = dev
                .allocate_memory(&info, None)
                .map_err(|e| map_vk_err("vkAllocateMemory", e))?;
            dev.bind_buffer_memory(self.buffer, self.memory, 0)
                .map_err(|e| map_vk_err("vkBindBufferMemory", e))?;
            self.mapped = dev
                .map_memory(self.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .map_err(|e| map_vk_err("vkMapMemory", e))?
                .cast();
        }
        self.capacity = size;
        self.profile = session.profile();
        Ok(())
    }
}
