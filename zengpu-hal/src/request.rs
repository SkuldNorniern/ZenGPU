use std::path::PathBuf;

use crate::types::{BackendPreference, Features, PowerPreference};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AdapterRequest {
    /// Preferred backend. `Auto` takes the first registered backend that has a match.
    pub backend: BackendPreference,
    pub power: PowerPreference,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeviceRequest {
    /// Features that must be present, or device creation fails.
    pub required: Features,
    /// Features to enable if available, ignored if not.
    pub optional: Features,
    /// Optional pipeline cache file, loaded and saved across device lifetimes.
    pub pipeline_cache_path: Option<PathBuf>,
}

/// Transfer paths a backend may implement.
///
/// The default of each refuses with `Unsupported`, so check before relying on one and fall back
/// when it is missing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct TransferCaps {
    pub texture_region_write: bool,
    pub buffer_texture_copy: bool,
    /// Uploads reuse staging memory instead of allocating per call.
    pub staged_uploads: bool,
    pub async_transfers: bool,
}

/// Counts since the device opened, for tuning upload patterns. Backends without counters report zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct UploadStats {
    /// Queue submissions made for texture writes.
    pub submits: u64,
    /// Staging buffers allocated for texture and async buffer writes.
    pub staging_buffers: u64,
    /// `write_buffer` calls that had to wait for work still using the buffer. Not zero in a frame
    /// loop means a stall: write to a buffer of another frame, or use `submit_write_buffer`.
    pub write_waits: u64,
}

impl UploadStats {
    pub fn new(submits: u64, staging_buffers: u64, write_waits: u64) -> Self {
        Self {
            submits,
            staging_buffers,
            write_waits,
        }
    }
}

/// Counts since the device opened, for `read_textures`. Backends without it report zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct ReadbackStats {
    /// Queue submissions made for texture reads.
    pub submits: u64,
    /// Staging buffers allocated for texture and async buffer reads. It stays flat while the pool
    /// is reused.
    pub staging_buffers: u64,
}

impl ReadbackStats {
    pub fn new(submits: u64, staging_buffers: u64) -> Self {
        Self {
            submits,
            staging_buffers,
        }
    }
}

/// `false` means refused or undefined. Check before relying on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct FormatCaps {
    pub sampled: bool,
    /// Sampled with linear filtering, not only nearest.
    pub filterable: bool,
    pub render_target: bool,
    pub blendable: bool,
    pub storage: bool,
}

/// Drivers move `budget` and `usage` over time. Read them again rather than caching them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct MemoryBudget {
    /// Device-local memory in total (all device-local heaps).
    pub device_local: u64,
    /// Budget, in bytes, before the driver starts evicting or failing.
    pub budget: u64,
    pub usage: u64,
}

impl MemoryBudget {
    pub fn headroom(&self) -> u64 {
        self.budget.saturating_sub(self.usage)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct HalCapabilities {
    pub graphics: bool,
    pub compute: bool,
    pub features: Features,
    pub transfers: TransferCaps,
}

impl HalCapabilities {
    pub fn all() -> Self {
        Self {
            graphics: true,
            compute: true,
            features: Features::COMPUTE | Features::GRAPHICS,
            transfers: TransferCaps {
                texture_region_write: false,
                buffer_texture_copy: false,
                staged_uploads: false,
                async_transfers: false,
            },
        }
    }

    pub fn compute_only() -> Self {
        Self {
            graphics: false,
            compute: true,
            features: Features::COMPUTE,
            transfers: TransferCaps {
                texture_region_write: false,
                buffer_texture_copy: false,
                staged_uploads: false,
                async_transfers: false,
            },
        }
    }

    pub fn with_features(mut self, features: Features) -> Self {
        self.features |= features;
        self
    }

    pub fn with_transfers(mut self, transfers: TransferCaps) -> Self {
        self.transfers = transfers;
        self
    }
}

/// Unsupported or unavailable values are zero.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub struct DeviceLimits {
    pub max_workgroup_size: [u32; 3],
    pub max_workgroup_invocations: u32,
    pub max_dispatch_size: [u32; 3],
    pub max_storage_buffer_range: u64,
    pub max_push_constant_size: u32,
    pub max_storage_buffers: u32,
    pub max_sampled_textures: u32,
    /// Storage texture slots (`Bindings::images`). 0 if compute cannot store to textures.
    pub max_storage_textures: u32,
    pub max_update_after_bind_descriptors: u32,
    /// Layers of a 2D-array texture that a shader can sample through the array table. 0 if the
    /// device cannot: callers fall back to one texture per tile.
    pub max_texture_array_layers: u32,
    pub max_memory_allocations: u32,
    pub timestamp_supported: bool,
    /// Nanoseconds per timestamp tick.
    pub timestamp_period_ns: f32,
    /// Parallel units (CUs, SMs, GPU cores), for sizing grids. 0 if unknown.
    pub compute_units: u32,
}
