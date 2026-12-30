//! What GPU work and open lists still use, and so may not be freed yet.

use super::*;

pub(super) enum DeferredVulkanResource {
    Buffer(u32, VulkanBuffer),
    Texture(u32, VulkanTexture),
    Sampler(u32, vk::Sampler),
    Pipeline(u32, VulkanPipeline),
    QueryPool(vk::QueryPool),
    Semaphore(vk::Semaphore),
}

/// A resource an open command list recorded against, by slot index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ListRef {
    Buffer(u32),
    Texture(u32),
    Pipeline(u32),
    QueryPool(u32),
}

/// Lock order: resource tables, then this. A list takes it while resolving a handle, so a
/// destroy sees the reference or the list sees the stale handle.
#[derive(Default)]
pub(crate) struct VulkanLifetimeState {
    /// Destroyed while work pending: freed when that work finishes.
    pub(super) deferred: Vec<(Stamp, DeferredVulkanResource)>,
    /// Last work on each lane per buffer (by bindless index).
    pub(super) buffer_use: HashMap<u32, Stamp>,
    /// Open lists recording against each resource.
    pub(super) open: HashMap<ListRef, u32>,
    /// Destroyed while an open list references them: native object kept until the last list lets
    /// go.
    pub(super) held: Vec<(ListRef, DeferredVulkanResource)>,
}

impl VulkanLifetimeState {
    /// One more open list references `key`.
    pub(crate) fn hold(&mut self, key: ListRef) {
        *self.open.entry(key).or_insert(0) += 1;
    }

    pub(super) fn is_open(&self, key: ListRef) -> bool {
        self.open.contains_key(&key)
    }

    /// Keeps a destroyed resource's native object for the open lists that reference it.
    pub(super) fn park(&mut self, key: ListRef, resource: DeferredVulkanResource) {
        self.held.push((key, resource));
    }

    /// A list lets go of `keys`. Held resources nobody references anymore are freed by the next
    /// garbage collection, once everything submitted so far is done.
    pub(crate) fn release(&mut self, keys: impl IntoIterator<Item = ListRef>, queues: &Queues) {
        for key in keys {
            let Some(count) = self.open.get_mut(&key) else {
                continue;
            };
            *count -= 1;
            if *count > 0 {
                continue;
            }
            self.open.remove(&key);
            let (free, keep): (Vec<_>, Vec<_>) = mem::take(&mut self.held)
                .into_iter()
                .partition(|(held, _)| *held == key);
            self.held = keep;
            for (_, resource) in &free {
                if let DeferredVulkanResource::Texture(_, texture) = resource {
                    queues.forget(texture.image);
                }
            }
            let submitted = queues.submitted();
            self.deferred
                .extend(free.into_iter().map(|(_, resource)| (submitted, resource)));
        }
    }

    /// The last work on each lane that used buffer slot `index`.
    pub(super) fn last_use(&self, index: u32) -> Stamp {
        self.buffer_use.get(&index).copied().unwrap_or_default()
    }

    /// Keeps the latest: threads submit and note it here in either order.
    pub(crate) fn mark_used(&mut self, indices: &[u32], stamp: Stamp) {
        for &index in indices {
            let last = self.buffer_use.entry(index).or_default();
            *last = last.latest(stamp);
        }
    }

    pub(super) fn take_ready(&mut self, done: Stamp) -> Vec<DeferredVulkanResource> {
        self.buffer_use.retain(|_, stamp| !stamp.reached_by(done));
        let (ready, waiting): (Vec<_>, Vec<_>) = mem::take(&mut self.deferred)
            .into_iter()
            .partition(|(stamp, _)| stamp.reached_by(done));
        self.deferred = waiting;
        ready.into_iter().map(|(_, resource)| resource).collect()
    }
}

pub(super) fn destroy_deferred_vulkan(
    inner: &VulkanDeviceInner,
    buffers: &Mutex<SlotMap<marker::Buffer, VulkanBuffer>>,
    textures: &Mutex<SlotMap<marker::Texture, VulkanTexture>>,
    samplers: &Mutex<SlotMap<marker::Sampler, vk::Sampler>>,
    pipelines: &Mutex<SlotMap<marker::Pipeline, VulkanPipeline>>,
    (level_slots, stand_in): (&Mutex<LevelSlots>, &StandIn),
    deferred: Vec<DeferredVulkanResource>,
) {
    for resource in deferred {
        match resource {
            DeferredVulkanResource::Buffer(index, buffer) => {
                stand_in.replace_buffer(index, &buffer);
                unsafe { buffer.destroy(&inner.device) };
                buffers.lock().unwrap().release_retired(index);
            }
            DeferredVulkanResource::Texture(index, texture) => {
                stand_in.replace_texture(index, &texture);
                {
                    let mut slots = level_slots.lock().unwrap();
                    for level in &texture.level_views {
                        slots.release(level.slot);
                    }
                }
                unsafe { texture.destroy(&inner.device) };
                textures.lock().unwrap().release_retired(index);
            }
            DeferredVulkanResource::Sampler(index, sampler) => {
                unsafe { inner.device.destroy_sampler(sampler, None) };
                samplers.lock().unwrap().release_retired(index);
            }
            DeferredVulkanResource::Pipeline(index, pipeline) => {
                let (pipeline, layout) = pipeline.handles();
                unsafe {
                    inner.device.destroy_pipeline(pipeline, None);
                    inner.device.destroy_pipeline_layout(layout, None);
                }
                pipelines.lock().unwrap().release_retired(index);
            }
            DeferredVulkanResource::QueryPool(pool) => {
                unsafe { inner.device.destroy_query_pool(pool, None) };
            }
            DeferredVulkanResource::Semaphore(semaphore) => {
                unsafe { inner.device.destroy_semaphore(semaphore, None) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Submissions race on the lifetime lock, so an earlier one can land after a later one.
    #[test]
    fn last_use_keeps_the_latest_of_each_lane() {
        let mut state = VulkanLifetimeState::default();
        for (main, compute) in [(6, 0), (5, 0), (0, 2)] {
            state.mark_used(&[7], Stamp { main, compute });
        }
        let last = Stamp {
            main: 6,
            compute: 2,
        };
        assert_eq!(state.last_use(7), last);
        // work on one lane says nothing about the other
        state.take_ready(Stamp {
            main: 9,
            compute: 1,
        });
        assert_eq!(state.last_use(7), last);
        state.take_ready(last);
        assert_eq!(state.last_use(7), Stamp::default());
    }
}
