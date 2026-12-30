//! Buffers and optimal-tiling images cut from bigger blocks. Each kind has a pool of its own, so
//! no buffer/image granularity padding is needed.

use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::{Arc, Mutex};

use ash::{Device, vk};

const BLOCK_BYTES: u64 = 16 << 20;
const MIN_BLOCK_BYTES: u64 = 1 << 20;
/// A block takes at most this share of its heap: the host-visible one can be 256 MiB.
const HEAP_SHARE: u64 = 64;
/// Alignment of mapped spans, the least `minMemoryMapAlignment` Vulkan allows.
const MAP_ALIGN: u64 = 64;
/// Empty blocks kept for reuse; alloc/free of block memory costs far more than a suballocation.
const IDLE_BYTES: u64 = 64 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    offset: u64,
    size: u64,
}

struct FreeRanges(Vec<Span>);

impl FreeRanges {
    fn new(size: u64) -> Self {
        Self(vec![Span { offset: 0, size }])
    }

    fn take(&mut self, size: u64, alignment: u64) -> Option<Span> {
        let (index, offset) = self
            .0
            .iter()
            .enumerate()
            .filter_map(|(i, span)| {
                let offset = span.offset.checked_add(alignment - 1)? / alignment * alignment;
                let end = offset.checked_add(size)?;
                (end <= span.offset + span.size).then_some((i, offset))
            })
            .min_by_key(|(i, _)| self.0[*i].size)?;
        let old = self.0.remove(index);
        if offset > old.offset {
            self.0.insert(
                index,
                Span {
                    offset: old.offset,
                    size: offset - old.offset,
                },
            );
        }
        let end = offset + size;
        if end < old.offset + old.size {
            let at = self.0.partition_point(|s| s.offset < end);
            self.0.insert(
                at,
                Span {
                    offset: end,
                    size: old.offset + old.size - end,
                },
            );
        }
        Some(Span { offset, size })
    }

    fn release(&mut self, span: Span) {
        let mut at = self.0.partition_point(|s| s.offset < span.offset);
        self.0.insert(at, span);
        if at > 0 && self.0[at - 1].offset + self.0[at - 1].size == self.0[at].offset {
            let right = self.0.remove(at);
            at -= 1;
            self.0[at].size += right.size;
        }
        if at + 1 < self.0.len() && self.0[at].offset + self.0[at].size == self.0[at + 1].offset {
            let right = self.0.remove(at + 1);
            self.0[at].size += right.size;
        }
    }
}

struct Block {
    // Does not own the logical device. Resources and their deferred destruction are
    // drained before VulkanDeviceInner destroys it.
    device: Device,
    memory: vk::DeviceMemory,
    memory_type: u32,
    size: u64,
    /// Start of the block on the host, null when it is not mapped. Freeing the memory unmaps it.
    mapped: *mut u8,
    free: Mutex<FreeRanges>,
}

// SAFETY: `mapped` is only handed out as disjoint spans, the rest is Send + Sync by itself
unsafe impl Send for Block {}
unsafe impl Sync for Block {}

impl Drop for Block {
    fn drop(&mut self) {
        unsafe { self.device.free_memory(self.memory, None) };
    }
}

/// A span of a block, given back on drop. Destroy the resource bound to it first.
pub(crate) struct Allocation {
    block: Arc<Block>,
    span: Span,
}

impl Allocation {
    pub(crate) fn memory(&self) -> vk::DeviceMemory {
        self.block.memory
    }

    pub(crate) fn offset(&self) -> u64 {
        self.span.offset
    }

    /// Start of the span on the host, null when its memory is not host visible.
    pub(crate) fn mapped(&self) -> *mut u8 {
        if self.block.mapped.is_null() {
            return null_mut();
        }
        // SAFETY: the whole block is mapped and the span is inside it
        unsafe { self.block.mapped.add(self.span.offset as usize) }
    }

    #[cfg(test)]
    pub(crate) fn reserved_bytes(&self) -> u64 {
        self.block.size
    }

    #[cfg(test)]
    pub(crate) fn used_bytes(&self) -> u64 {
        self.span.size
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        self.block.free.lock().unwrap().release(self.span);
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Resource {
    Image(vk::Image),
    Buffer(vk::Buffer),
}

/// What a resource asks of its memory, from the driver.
#[derive(Clone, Copy)]
pub(crate) struct Need {
    pub(crate) resource: Resource,
    pub(crate) memory: vk::MemoryRequirements,
    /// The driver wants the resource to have memory of its own.
    pub(crate) dedicated: bool,
}

impl Need {
    pub(crate) fn image(device: &Device, image: vk::Image) -> Self {
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut memory = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        let info = vk::ImageMemoryRequirementsInfo2::default().image(image);
        unsafe { device.get_image_memory_requirements2(&info, &mut memory) };
        let memory = memory.memory_requirements;
        Self::new(Resource::Image(image), memory, dedicated)
    }

    pub(crate) fn buffer(device: &Device, buffer: vk::Buffer) -> Self {
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut memory = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        let info = vk::BufferMemoryRequirementsInfo2::default().buffer(buffer);
        unsafe { device.get_buffer_memory_requirements2(&info, &mut memory) };
        let memory = memory.memory_requirements;
        Self::new(Resource::Buffer(buffer), memory, dedicated)
    }

    fn new(
        resource: Resource,
        memory: vk::MemoryRequirements,
        dedicated: vk::MemoryDedicatedRequirements<'_>,
    ) -> Self {
        Self {
            resource,
            memory,
            dedicated: dedicated.requires_dedicated_allocation == vk::TRUE
                || dedicated.prefers_dedicated_allocation == vk::TRUE,
        }
    }
}

/// Memory for `image` alone that crosses devices, exported or imported as `external` says.
pub(crate) fn for_one_image<T: vk::ExtendsMemoryAllocateInfo>(
    device: &Device,
    memory_type: u32,
    size: u64,
    image: vk::Image,
    external: &mut T,
) -> Result<Allocation, vk::Result> {
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let info = vk::MemoryAllocateInfo::default()
        .allocation_size(size)
        .memory_type_index(memory_type)
        .push_next(&mut dedicated)
        .push_next(external);
    let memory = unsafe { device.allocate_memory(&info, None) }?;
    let block = Block {
        device: device.clone(),
        memory,
        memory_type,
        size,
        mapped: null_mut(),
        free: Mutex::new(FreeRanges(Vec::new())),
    };
    Ok(Allocation {
        block: Arc::new(block),
        span: Span { offset: 0, size },
    })
}

/// Blocks of one kind of resource.
#[derive(Default)]
pub(crate) struct Pool {
    // Blocks stay alive here so churn reuses them. A block nobody else holds is idle, and at
    // most `IDLE_BYTES` of idle blocks are kept; the rest are freed on the next allocate.
    blocks: Vec<Arc<Block>>,
    #[cfg(test)]
    pub(crate) force_dedicated: bool,
}

impl Pool {
    /// True when no allocation lives in any block.
    #[cfg(test)]
    pub(crate) fn blocks_empty(&self) -> bool {
        self.blocks
            .iter()
            .all(|block| Arc::strong_count(block) == 1)
    }

    #[cfg(test)]
    pub(crate) fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Frees idle blocks beyond `keep` bytes, and returns the bytes freed.
    pub(crate) fn trim(&mut self, mut keep: u64) -> u64 {
        let mut freed = 0;
        self.blocks.retain(|block| {
            if Arc::strong_count(block) > 1 {
                return true;
            }
            if block.size <= keep {
                keep -= block.size;
                return true;
            }
            freed += block.size;
            false
        });
        freed
    }

    /// Lets go of every block, so only live allocations keep one. The device calls this before it
    /// goes away.
    pub(crate) fn release_all(&mut self) {
        self.blocks.clear();
    }

    /// Memory of `memory_type` for `need`, mapped when the type is host visible. `None` when the
    /// heap has no room.
    pub(crate) fn allocate(
        &mut self,
        device: &Device,
        types: &vk::PhysicalDeviceMemoryProperties,
        memory_type: u32,
        need: Need,
    ) -> Option<Allocation> {
        let kind = types.memory_types[memory_type as usize];
        let heap = types.memory_heaps[kind.heap_index as usize].size;
        let map = matches!(need.resource, Resource::Buffer(_))
            && kind
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let need_bytes = need.memory.size;
        let alignment = need.memory.alignment.max(if map { MAP_ALIGN } else { 1 });

        let most = (heap / HEAP_SHARE).clamp(MIN_BLOCK_BYTES, BLOCK_BYTES);
        let pooled = !need.dedicated && need_bytes <= most / 2;
        #[cfg(test)]
        let pooled = pooled && !self.force_dedicated;
        if !pooled {
            let block =
                self.make_block(device, memory_type, need_bytes, map, Some(need.resource))?;
            return Self::cut(&block, need_bytes, alignment);
        }

        let _ = self.trim(IDLE_BYTES);
        let mut block_bytes = (need_bytes * 4)
            .next_power_of_two()
            .clamp(MIN_BLOCK_BYTES, most);
        for block in &self.blocks {
            if block.memory_type == memory_type {
                if let Some(found) = Self::cut(block, need_bytes, alignment) {
                    return Some(found);
                }
                block_bytes = block_bytes.max((block.size * 2).min(most));
            }
        }
        if let Some(block) = self.make_block(device, memory_type, block_bytes, map, None) {
            let found = Self::cut(&block, need_bytes, alignment);
            self.blocks.push(block);
            return found;
        }
        // A block can fail under pressure while the exact size still fits.
        let block = self.make_block(device, memory_type, need_bytes, map, Some(need.resource))?;
        Self::cut(&block, need_bytes, alignment)
    }

    fn cut(block: &Arc<Block>, size: u64, alignment: u64) -> Option<Allocation> {
        let span = block.free.lock().unwrap().take(size, alignment)?;
        Some(Allocation {
            block: Arc::clone(block),
            span,
        })
    }

    /// A block of `size` bytes, for `owner` alone if given.
    fn make_block(
        &mut self,
        device: &Device,
        memory_type: u32,
        size: u64,
        map: bool,
        owner: Option<Resource>,
    ) -> Option<Arc<Block>> {
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default();
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(memory_type);
        if let Some(owner) = owner {
            dedicated = match owner {
                Resource::Image(image) => dedicated.image(image),
                Resource::Buffer(buffer) => dedicated.buffer(buffer),
            };
            info = info.push_next(&mut dedicated);
        }
        let make = || unsafe { device.allocate_memory(&info, None) }.ok();
        let memory = match make() {
            Some(memory) => memory,
            // idle blocks are only a cache: give them back before giving up
            None if self.trim(0) > 0 => make()?,
            None => return None,
        };
        let mut block = Block {
            device: device.clone(),
            memory,
            memory_type,
            size,
            mapped: null_mut(),
            free: Mutex::new(FreeRanges::new(size)),
        };
        if map {
            let flags = vk::MemoryMapFlags::empty();
            let mapped: *mut c_void =
                unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, flags) }.ok()?;
            block.mapped = mapped.cast();
        }
        Some(Arc::new(block))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_padding_is_reused_and_both_neighbors_coalesce() {
        let mut ranges = FreeRanges::new(1024);
        let a = ranges.take(17, 16).unwrap();
        let b = ranges.take(100, 256).unwrap();
        assert_eq!(b.offset, 256);
        let c = ranges.take(32, 32).unwrap();
        assert_eq!(c.offset, 32, "alignment padding remains available");
        assert!(ranges.take(1024, 1).is_none());
        for span in [a, b, c] {
            ranges.release(span);
        }
        assert_eq!(
            ranges.0,
            [Span {
                offset: 0,
                size: 1024
            }]
        );
        assert_eq!(ranges.take(1024, 1).unwrap().offset, 0);
    }

    #[test]
    fn fragmented_allocations_never_overlap_and_all_space_returns() {
        let mut ranges = FreeRanges::new(65536);
        let mut live = Vec::<Span>::new();
        let mut seed = 42u64;
        for _ in 0..10000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            if seed & 3 == 0 && !live.is_empty() {
                let index = seed as usize % live.len();
                ranges.release(live.swap_remove(index));
            } else {
                let alignment = 1 << ((seed >> 16) % 10);
                let size = (seed >> 32) % 1000 + 1;
                if let Some(span) = ranges.take(size, alignment) {
                    assert_eq!(span.offset % alignment, 0);
                    assert!(span.offset + span.size <= 65536);
                    assert!(
                        live.iter().all(|s| span.offset >= s.offset + s.size
                            || span.offset + span.size <= s.offset)
                    );
                    live.push(span);
                }
            }
        }
        for span in live {
            ranges.release(span);
        }
        assert_eq!(
            ranges.0,
            [Span {
                offset: 0,
                size: 65536
            }]
        );
    }
}
