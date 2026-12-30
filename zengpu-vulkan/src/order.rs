//! Which work waits for which. Two steps wait only when they share something one of them writes.

use std::collections::HashMap;

use ash::{Device, khr, vk};

use crate::barrier;

/// Where a step touches memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Scope {
    Compute,
    Transfer,
    /// Counts of an indirect dispatch. Never writes.
    Indirect,
    /// Everything a render pass does with buffers and sampled textures. Attachments have their own
    /// layout barriers.
    Draw,
}

const SCOPES: usize = 4;

impl Scope {
    const ALL: [Self; SCOPES] = [Self::Compute, Self::Transfer, Self::Indirect, Self::Draw];

    fn stages(self) -> vk::PipelineStageFlags {
        use vk::PipelineStageFlags as Stage;
        match self {
            Self::Compute => Stage::COMPUTE_SHADER,
            Self::Transfer => Stage::TRANSFER,
            Self::Indirect => Stage::DRAW_INDIRECT,
            Self::Draw => {
                Stage::DRAW_INDIRECT
                    | Stage::VERTEX_INPUT
                    | Stage::VERTEX_SHADER
                    | Stage::FRAGMENT_SHADER
            }
        }
    }

    fn writes(self) -> vk::AccessFlags {
        match self {
            Self::Compute | Self::Draw => vk::AccessFlags::SHADER_WRITE,
            Self::Transfer => vk::AccessFlags::TRANSFER_WRITE,
            Self::Indirect => vk::AccessFlags::empty(),
        }
    }

    fn reads(self) -> vk::AccessFlags {
        use vk::AccessFlags as Access;
        match self {
            Self::Compute => Access::SHADER_READ,
            Self::Transfer => Access::TRANSFER_READ,
            Self::Indirect => Access::INDIRECT_COMMAND_READ,
            Self::Draw => {
                Access::INDIRECT_COMMAND_READ
                    | Access::INDEX_READ
                    | Access::VERTEX_ATTRIBUTE_READ
                    | Access::SHADER_READ
            }
        }
    }
}

/// What a step touches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Key {
    /// By bindless slot.
    Buffer(u32),
    /// By the slot of its handle, all levels as one.
    Texture(u32),
    /// Not known: it may be any of them.
    Any,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Use {
    pub key: Key,
    pub scope: Scope,
    pub write: bool,
}

/// The last step that wrote or read something, by scope. Steps count from 1.
#[derive(Debug, Clone, Copy, Default)]
struct Touch {
    wrote: [u32; SCOPES],
    read: [u32; SCOPES],
}

impl Touch {
    fn note(&mut self, scope: Scope, write: bool, step: u32) {
        let steps = if write {
            &mut self.wrote
        } else {
            &mut self.read
        };
        steps[scope as usize] = step;
    }
}

/// The steps of one command buffer.
#[derive(Default)]
pub(crate) struct Order {
    step: u32,
    touched: HashMap<Key, Touch>,
    /// Newest step of all, by scope.
    latest: Touch,
    /// `[from][to]`: `to` sees the writes `from` made up to this step.
    seen: [[u32; SCOPES]; SCOPES],
    /// `[from][to]`: `to` runs after `from` up to this step.
    waited: [[u32; SCOPES]; SCOPES],
    /// Earlier submissions may still draw from what this one writes.
    unopened: bool,
}

/// What has to finish before a step, as scope bits for each scope that waits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Waits {
    runs: [u8; SCOPES],
    writes: [u8; SCOPES],
    /// Also for all earlier work on the queue.
    opens: bool,
}

impl Order {
    /// `after_draws`: the first step also waits for all earlier work on the queue.
    pub(crate) fn new(after_draws: bool) -> Self {
        Self {
            unopened: after_draws,
            ..Self::default()
        }
    }

    /// Adds a step and tells what it waits for.
    pub(crate) fn step(&mut self, uses: &[Use]) -> Waits {
        let waits = self.wait(uses);
        self.note(uses);
        waits
    }

    /// Starts a step that does `uses`, still to be noted.
    pub(crate) fn wait(&mut self, uses: &[Use]) -> Waits {
        let before = self.step;
        self.step += 1;
        let mut waits = Waits::default();
        let any = self.touched.get(&Key::Any).copied().unwrap_or_default();
        for used in uses {
            let touch = match used.key {
                Key::Any => self.latest,
                key => self.touched.get(&key).copied().unwrap_or_default(),
            };
            let to = used.scope as usize;
            for from in 0..SCOPES {
                if touch.wrote[from].max(any.wrote[from]) > self.seen[from][to] {
                    waits.writes[to] |= 1 << from;
                    waits.runs[to] |= 1 << from;
                } else if used.write
                    // what a pass writes is not known when it starts, and a wait for the draws
                    // before each pass would keep passes from overlapping
                    && !(from == Scope::Draw as usize && used.scope == Scope::Draw)
                    && touch.read[from].max(any.read[from]) > self.waited[from][to]
                {
                    waits.runs[to] |= 1 << from;
                }
            }
        }
        if self.unopened && uses.iter().any(|used| used.scope != Scope::Draw) {
            self.unopened = false;
            waits.opens = true;
        }
        for to in Scope::ALL {
            let to = to as usize;
            for from in 0..SCOPES {
                let opened = waits.opens && to != Scope::Draw as usize;
                if opened || waits.runs[to] & 1 << from != 0 {
                    self.waited[from][to] = before;
                }
                if opened || waits.writes[to] & 1 << from != 0 {
                    self.seen[from][to] = before;
                }
            }
        }
        waits
    }

    /// Notes what the step started last did.
    pub(crate) fn note(&mut self, uses: &[Use]) {
        for used in uses {
            let touch = self.touched.entry(used.key).or_default();
            touch.note(used.scope, used.write, self.step);
            self.latest.note(used.scope, used.write, self.step);
        }
    }

    /// Hands the writes on to whatever comes next: later submissions and the host. What draws only
    /// read is not waited for here, the next writer does that.
    pub(crate) fn close(&self, graphics: bool) -> Option<vk::MemoryBarrier2<'static>> {
        let mut stages = vk::PipelineStageFlags::empty();
        let mut access = vk::AccessFlags::empty();
        for scope in Scope::ALL {
            let wrote = self.latest.wrote[scope as usize] != 0;
            if wrote || (scope != Scope::Draw && self.latest.read[scope as usize] != 0) {
                stages |= scope.stages();
            }
            if wrote {
                access |= scope.writes();
            }
        }
        if stages.is_empty() {
            return None;
        }
        let (buffers, _) = barrier::buffer_users(graphics);
        let (images, _) = barrier::image_users(graphics);
        Some(memory(
            (stages, access),
            (
                buffers | images | vk::PipelineStageFlags::HOST,
                vk::AccessFlags::MEMORY_READ
                    | vk::AccessFlags::MEMORY_WRITE
                    | vk::AccessFlags::HOST_READ,
            ),
        ))
    }
}

impl Waits {
    /// Records the barriers, none when nothing has to wait.
    ///
    /// # Safety
    /// `cmd` must be recording on `dev`, outside a render pass.
    pub(crate) unsafe fn record(
        &self,
        dev: &Device,
        sync2: Option<&khr::synchronization2::Device>,
        cmd: vk::CommandBuffer,
    ) {
        if *self == Self::default() {
            return;
        }
        let mut barriers = [vk::MemoryBarrier2::default(); SCOPES + 1];
        let mut count = 0;
        let mut add = |barrier| {
            barriers[count] = barrier;
            count += 1;
        };
        if self.opens {
            let first = [Scope::Compute, Scope::Transfer, Scope::Indirect];
            let to =
                first
                    .into_iter()
                    .fold(Default::default(), |(stages, access), scope: Scope| {
                        (
                            stages | scope.stages(),
                            access | scope.reads() | scope.writes(),
                        )
                    });
            add(memory(
                (
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::AccessFlags::MEMORY_WRITE,
                ),
                to,
            ));
        }
        for to in Scope::ALL {
            let (runs, writes) = (self.runs[to as usize], self.writes[to as usize]);
            if runs == 0 || (self.opens && to != Scope::Draw) {
                continue;
            }
            let mut from = (vk::PipelineStageFlags::empty(), vk::AccessFlags::empty());
            for scope in Scope::ALL {
                if runs & 1 << scope as u8 != 0 {
                    from.0 |= scope.stages();
                }
                if writes & 1 << scope as u8 != 0 {
                    from.1 |= scope.writes();
                }
            }
            // nothing written, nothing to make visible
            let access = if writes == 0 {
                vk::AccessFlags::empty()
            } else {
                to.reads() | to.writes()
            };
            add(memory(from, (to.stages(), access)));
        }
        unsafe { record(dev, sync2, cmd, &barriers[..count]) };
    }
}

type Side = (vk::PipelineStageFlags, vk::AccessFlags);

/// The flags of `VK_KHR_synchronization2` keep the bits of the old ones.
fn memory(from: Side, to: Side) -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::from_raw(from.0.as_raw().into()))
        .src_access_mask(vk::AccessFlags2::from_raw(from.1.as_raw().into()))
        .dst_stage_mask(vk::PipelineStageFlags2::from_raw(to.0.as_raw().into()))
        .dst_access_mask(vk::AccessFlags2::from_raw(to.1.as_raw().into()))
}

/// Records `barriers` in one call. Without `sync2` the stages of all of them merge.
///
/// # Safety
/// `cmd` must be recording on `dev`, outside a render pass. Every flag must be one the old barriers
/// have.
pub(crate) unsafe fn record(
    dev: &Device,
    sync2: Option<&khr::synchronization2::Device>,
    cmd: vk::CommandBuffer,
    barriers: &[vk::MemoryBarrier2<'_>],
) {
    if let Some(sync2) = sync2 {
        let info = vk::DependencyInfo::default().memory_barriers(barriers);
        unsafe { sync2.cmd_pipeline_barrier2(cmd, &info) };
        return;
    }
    let mut stages = [vk::PipelineStageFlags::empty(); 2];
    let mut merged = vk::MemoryBarrier::default();
    for barrier in barriers {
        stages[0] |= vk::PipelineStageFlags::from_raw(barrier.src_stage_mask.as_raw() as u32);
        stages[1] |= vk::PipelineStageFlags::from_raw(barrier.dst_stage_mask.as_raw() as u32);
        merged.src_access_mask |=
            vk::AccessFlags::from_raw(barrier.src_access_mask.as_raw() as u32);
        merged.dst_access_mask |=
            vk::AccessFlags::from_raw(barrier.dst_access_mask.as_raw() as u32);
    }
    let none = vk::DependencyFlags::empty();
    unsafe { dev.cmd_pipeline_barrier(cmd, stages[0], stages[1], none, &[merged], &[], &[]) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel(reads: &[u32], writes: &[u32]) -> Vec<Use> {
        let to_use = |write| {
            move |&slot: &u32| Use {
                key: Key::Buffer(slot),
                scope: Scope::Compute,
                write,
            }
        };
        let reads = reads.iter().map(to_use(false));
        reads.chain(writes.iter().map(to_use(true))).collect()
    }

    fn free(waits: Waits) -> bool {
        waits == Waits::default()
    }

    #[test]
    fn work_that_shares_only_reads_does_not_wait() {
        let mut order = Order::new(false);
        assert!(free(order.step(&kernel(&[0], &[1]))));
        assert!(free(order.step(&kernel(&[0], &[2]))));
        assert!(free(order.step(&kernel(&[0, 0], &[3]))));
    }

    #[test]
    fn every_kind_of_conflict_waits() {
        for (first, second, sees) in [
            (kernel(&[], &[1]), kernel(&[1], &[2]), true),
            (kernel(&[], &[1]), kernel(&[], &[1]), true),
            // nothing to see after a read, only to run later
            (kernel(&[1], &[2]), kernel(&[], &[1]), false),
        ] {
            let mut order = Order::new(false);
            order.step(&first);
            let waits = order.step(&second);
            assert_eq!(waits.runs[Scope::Compute as usize], 1);
            assert_eq!(waits.writes[Scope::Compute as usize] != 0, sees);
        }
    }

    #[test]
    fn one_wait_covers_all_work_before_it() {
        let mut order = Order::new(false);
        order.step(&kernel(&[], &[1]));
        order.step(&kernel(&[], &[2]));
        assert!(!free(order.step(&kernel(&[1], &[3]))));
        assert!(free(order.step(&kernel(&[2], &[4]))));
        // but not the work after it
        assert!(!free(order.step(&kernel(&[3], &[5]))));
    }

    #[test]
    fn a_wait_for_running_does_not_count_as_seeing() {
        let mut order = Order::new(false);
        order.step(&kernel(&[1], &[2]));
        order.step(&kernel(&[], &[1]));
        let waits = order.step(&kernel(&[2], &[3]));
        assert_ne!(waits.writes[Scope::Compute as usize], 0);
    }

    #[test]
    fn a_step_that_reads_and_writes_waits_for_earlier_readers() {
        let mut order = Order::new(false);
        order.step(&kernel(&[1], &[2]));
        assert!(!free(order.step(&kernel(&[1], &[1]))));
    }

    #[test]
    fn unknown_work_conflicts_with_everything() {
        let any = |write| {
            [Use {
                key: Key::Any,
                scope: Scope::Draw,
                write,
            }]
        };
        let mut order = Order::new(false);
        order.step(&kernel(&[], &[1]));
        assert!(!free(order.step(&any(false))));
        assert!(!free(order.step(&kernel(&[], &[7]))));
        assert!(free(order.step(&kernel(&[8], &[]))));
        order.step(&any(true));
        assert!(!free(order.step(&kernel(&[8], &[]))));
    }

    #[test]
    fn the_first_step_opens_once() {
        let mut order = Order::new(true);
        assert!(order.step(&kernel(&[], &[1])).opens);
        assert!(free(order.step(&kernel(&[], &[2]))));
    }
}
