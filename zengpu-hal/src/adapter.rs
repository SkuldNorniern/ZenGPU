//! `GpuInstance` enumerates adapters; `GpuAdapter` opens a logical device. Object-safe: the backend
//! is chosen at runtime, not monomorphised.

use crate::device::GpuDevice;
use crate::error::Result;
use crate::request::{AdapterRequest, DeviceLimits, DeviceRequest, HalCapabilities};
use crate::types::BackendPreference;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DeviceType {
    Discrete,
    Integrated,
    /// Software adapter, e.g. the ZenGPU reference oracle.
    Cpu,
    Virtual,
    Unknown,
}

#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AdapterInfo {
    pub name: String,
    /// PCI vendor ID (0 for software/CPU adapters).
    pub vendor: u32,
    /// PCI device ID (0 for software/CPU adapters).
    pub device: u32,
    pub device_type: DeviceType,
    pub backend: BackendPreference,
}

impl AdapterInfo {
    /// `name` on `backend`, with no PCI ids and an unknown type.
    pub fn new(name: impl Into<String>, backend: BackendPreference) -> Self {
        Self {
            name: name.into(),
            vendor: 0,
            device: 0,
            device_type: DeviceType::Unknown,
            backend,
        }
    }
}

/// `Send + Sync`, so adapter selection can run off the main thread.
pub trait GpuAdapter: Send + Sync {
    fn info(&self) -> &AdapterInfo;

    fn capabilities(&self) -> HalCapabilities;

    /// Backends override this when limits are known before device creation.
    fn limits(&self) -> DeviceLimits {
        DeviceLimits::default()
    }

    /// Opens a logical device for this adapter.
    ///
    /// # Errors
    ///
    /// Returns [`crate::GpuError`] if `req.required` features are missing or creation fails.
    fn open(&self, req: DeviceRequest) -> Result<Box<dyn GpuDevice>>;
}

/// Enumerates adapters. Surfaces come from backend constructors, such as
/// `VulkanInstance::create_2d_surface`, because there is no generic `Surface` trait yet. `Send +
/// Sync`, so create it once and share it across threads.
pub trait GpuInstance: Send + Sync {
    /// Returns the adapters in driver enumeration order.
    fn enumerate_adapters(&self) -> Vec<Box<dyn GpuAdapter>>;

    /// Picks the best adapter by priority: device type, power preference, then enumeration order.
    /// Returns `None` if nothing matches.
    fn request_adapter(&self, req: AdapterRequest) -> Option<Box<dyn GpuAdapter>>;
}
