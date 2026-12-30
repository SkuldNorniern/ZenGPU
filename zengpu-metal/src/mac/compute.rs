//! Compute dispatches, checked and resolved to Metal objects before any is encoded.

use std::ffi::c_void;

use metal::{
    Buffer, ComputeCommandEncoderRef, ComputePipelineState, MTLSize, SamplerState, Texture,
};
use zengpu_hal::{
    BufferUsage, DispatchOp, GpuError, IndirectDispatchOp, Result, TextureUsage, UsageError,
};

use super::device::{Inner, LEVEL_VIEW_BASE, MetalPipeline, lock, pack_scalars};

/// Compute argument table sizes on every Metal GPU family ZenGPU runs on.
const MAX_BUFFER_SLOTS: usize = 31;
const MAX_SAMPLER_SLOTS: usize = 16;
const MAX_TEXTURE_SLOTS: usize = 128;
/// `setBytes` limit.
const MAX_PUSH_BYTES: usize = 4096;

pub(crate) struct ResolvedDispatch {
    state: ComputePipelineState,
    block: [u32; 3],
    grid: [u32; 3],
    buffers: Vec<Buffer>,
    sampled: Vec<(Texture, SamplerState)>,
    images: Vec<Texture>,
    push: Vec<u8>,
    /// The group counts the GPU wrote, and where, in place of `grid`.
    indirect: Option<(Buffer, u64)>,
}

impl ResolvedDispatch {
    pub(crate) fn encode(&self, enc: &ComputeCommandEncoderRef) {
        // Metal rejects an empty grid; it runs nothing anyway.
        if self.indirect.is_none() && self.grid.contains(&0) {
            return;
        }
        enc.set_compute_pipeline_state(&self.state);
        for (i, b) in self.buffers.iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        for (i, (tex, smp)) in self.sampled.iter().enumerate() {
            enc.set_texture(i as u64, Some(tex));
            enc.set_sampler_state(i as u64, Some(smp));
        }
        for (i, tex) in self.images.iter().enumerate() {
            enc.set_texture((self.sampled.len() + i) as u64, Some(tex));
        }
        if !self.push.is_empty() {
            enc.set_bytes(
                self.buffers.len() as u64,
                self.push.len() as u64,
                self.push.as_ptr() as *const c_void,
            );
        }
        let [bx, by, bz] = self.block.map(u64::from);
        if let Some((args, offset)) = &self.indirect {
            enc.dispatch_thread_groups_indirect(args, *offset, MTLSize::new(bx, by, bz));
            return;
        }
        let [gx, gy, gz] = self.grid.map(u64::from);
        enc.dispatch_thread_groups(MTLSize::new(gx, gy, gz), MTLSize::new(bx, by, bz));
    }
}

impl Inner {
    /// Dispatches a compute pipeline.
    ///
    /// Buffers in `bindings.buffers` bind to `[[buffer(0..n)]]`, and scalars pack into `Push` at
    /// `[[buffer(n)]]`. Textures in `bindings.textures` (table slots) bind to `[[texture(0..t)]]`,
    /// samplers to `[[sampler(0..t)]]`, and storage images follow. `grid` is the threadgroup count.
    /// The pipeline's `block` is threads per threadgroup.
    pub(crate) fn resolve_dispatch(&self, op: &DispatchOp<'_>) -> Result<ResolvedDispatch> {
        let (state, block) = match lock(&self.pipelines)?.get(op.pipeline) {
            Some(MetalPipeline::Compute { state, block }) => (state.clone(), *block),
            Some(MetalPipeline::Render(_)) => {
                return Err(GpuError::Dispatch(
                    "metal: dispatch needs a compute pipeline".into(),
                ));
            }
            None => return Err(GpuError::Backend("metal: invalid pipeline handle".into())),
        };
        let threads = u64::from(block[0]) * u64::from(block[1]) * u64::from(block[2]);
        if threads == 0 || threads > state.max_total_threads_per_threadgroup() {
            return Err(GpuError::Dispatch(format!(
                "metal: workgroup of {threads} threads; this pipeline allows {}",
                state.max_total_threads_per_threadgroup()
            )));
        }
        let b = &op.bindings;
        let buffer_slots = b.buffers.len() + usize::from(!b.scalars.is_empty());
        let texture_slots = b.textures.len() + b.images.len();
        if buffer_slots > MAX_BUFFER_SLOTS
            || b.textures.len() > MAX_SAMPLER_SLOTS
            || texture_slots > MAX_TEXTURE_SLOTS
        {
            return Err(GpuError::Dispatch(format!(
                "metal: {} buffers{}, {} sampled textures and {} images exceed the argument \
                 table ({MAX_BUFFER_SLOTS} buffer, {MAX_SAMPLER_SLOTS} sampler and \
                 {MAX_TEXTURE_SLOTS} texture slots)",
                b.buffers.len(),
                if b.scalars.is_empty() {
                    ""
                } else {
                    " plus push data"
                },
                b.textures.len(),
                b.images.len(),
            )));
        }
        if b.scalars.len() * 4 > MAX_PUSH_BYTES {
            return Err(GpuError::Dispatch(format!(
                "metal: {} scalars exceed the {MAX_PUSH_BYTES}-byte push block",
                b.scalars.len()
            )));
        }
        let buffers: Vec<Buffer> = {
            let table = lock(&self.buffers)?;
            op.bindings
                .buffers
                .iter()
                .map(|&slot| {
                    table
                        .get_by_slot_index(slot)
                        .map(|b| b.buf.clone())
                        .ok_or_else(|| {
                            GpuError::Backend("metal: invalid buffer slot in bindings".into())
                        })
                })
                .collect::<Result<_>>()?
        };
        let sampled: Vec<(Texture, SamplerState)> = {
            let table = lock(&self.table)?;
            // depth textures sit in a table of their own, at the same slots
            let depth = lock(&self.depth_table)?;
            op.bindings
                .textures
                .iter()
                .map(|&slot| {
                    table
                        .get(slot)
                        .or_else(|| depth.as_ref()?.get(slot))
                        .ok_or_else(|| {
                            GpuError::Backend("metal: texture slot in bindings is not bound".into())
                        })
                })
                .collect::<Result<_>>()?
        };
        let images: Vec<Texture> = {
            let textures = lock(&self.textures)?;
            let views = lock(&self.level_views)?;
            op.bindings
                .images
                .iter()
                .map(|&slot| {
                    if slot >= LEVEL_VIEW_BASE {
                        return views.get(slot).ok_or_else(|| {
                            GpuError::Backend("metal: invalid image slot in bindings".into())
                        });
                    }
                    match textures.get_by_slot_index(slot) {
                        Some(t) if t.desc.usage.contains(TextureUsage::STORAGE) => {
                            Ok(if t.desc.array_layers > 1 {
                                t.level_view(0, 0)
                            } else {
                                t.tex.clone()
                            })
                        }
                        Some(_) => Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                            resource: "bound image",
                            needed: "STORAGE",
                        })),
                        None => Err(GpuError::Backend(
                            "metal: invalid image slot in bindings".into(),
                        )),
                    }
                })
                .collect::<Result<_>>()?
        };
        Ok(ResolvedDispatch {
            state,
            block,
            grid: op.grid,
            buffers,
            sampled,
            images,
            push: pack_scalars(op.bindings.scalars),
            indirect: None,
        })
    }

    /// A dispatch whose group counts are three `u32` at `op.offset` in `op.args`.
    pub(crate) fn resolve_indirect(&self, op: &IndirectDispatchOp<'_>) -> Result<ResolvedDispatch> {
        let args = {
            let buffers = lock(&self.buffers)?;
            let args = buffers
                .get(op.args)
                .ok_or_else(|| GpuError::Backend("metal: invalid indirect buffer handle".into()))?;
            if !args.usage.contains(BufferUsage::INDIRECT) {
                return Err(GpuError::InvalidUsage(UsageError::MissingUsage {
                    resource: "indirect dispatch arguments",
                    needed: "INDIRECT",
                }));
            }
            let fits = op.offset.is_multiple_of(4)
                && op
                    .offset
                    .checked_add(12)
                    .is_some_and(|end| end <= args.size);
            if !fits {
                return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                    format!(
                        "indirect dispatch arguments at {} do not fit {} bytes, 4 aligned",
                        op.offset, args.size
                    ),
                )));
            }
            args.buf.clone()
        };
        let mut resolved = self.resolve_dispatch(&DispatchOp {
            pipeline: op.pipeline,
            bindings: op.bindings,
            grid: [1, 1, 1],
        })?;
        resolved.indirect = Some((args, op.offset));
        Ok(resolved)
    }
}
