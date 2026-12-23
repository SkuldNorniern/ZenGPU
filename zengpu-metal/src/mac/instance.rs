//! Finds Metal devices.

use metal::Device;
use zengpu_hal::{
    AdapterInfo, AdapterRequest, BackendPreference, DeviceRequest, DeviceType, Features,
    GpuAdapter, GpuDevice, GpuError, GpuInstance, HalCapabilities, PowerPreference, Result,
};

use super::device::{MetalDevice, capabilities, shared_memory};

/// Apple's PCI vendor ID, reported for every Metal device.
const APPLE_VENDOR: u32 = 0x106b;

/// Entry point for the Metal backend: one adapter per `MTLDevice`, including eGPUs.
#[derive(Default)]
pub struct MetalInstance;

impl MetalInstance {
    pub fn new() -> Self {
        Self
    }

    /// Same as `new`. Metal needs nothing extra to present. Named to match Vulkan.
    pub fn new_with_surface() -> Result<Self> {
        Ok(Self)
    }

    pub fn graphics_adapters(&self) -> Vec<MetalAdapter> {
        self.metal_adapters()
    }

    pub fn request_graphics_adapter(&self) -> Option<MetalAdapter> {
        self.request_metal_adapter()
    }

    pub fn graphics_adapter_by_uuid(&self, uuid: [u8; 16]) -> Option<MetalAdapter> {
        self.metal_adapter_by_uuid(uuid)
    }

    pub fn metal_adapters(&self) -> Vec<MetalAdapter> {
        Device::all().into_iter().map(MetalAdapter::new).collect()
    }

    /// Returns the device the system picks for high-performance apps.
    pub fn request_metal_adapter(&self) -> Option<MetalAdapter> {
        self.request_metal_adapter_with_pref(PowerPreference::HighPerformance)
    }

    /// Returns the low-power device if asked for and present, else the system default.
    pub fn request_metal_adapter_with_pref(&self, pref: PowerPreference) -> Option<MetalAdapter> {
        if pref == PowerPreference::LowPower
            && let Some(low) = self
                .metal_adapters()
                .into_iter()
                .find(|a| is_low_power(&a.device))
        {
            return Some(low);
        }
        Device::system_default()
            .map(MetalAdapter::new)
            .or_else(|| self.metal_adapters().into_iter().next())
    }

    /// `None` if that device is gone.
    pub fn metal_adapter_by_uuid(&self, uuid: [u8; 16]) -> Option<MetalAdapter> {
        self.metal_adapters().into_iter().find(|a| a.uuid() == uuid)
    }
}

impl GpuInstance for MetalInstance {
    fn enumerate_adapters(&self) -> Vec<Box<dyn GpuAdapter>> {
        self.metal_adapters()
            .into_iter()
            .map(|a| Box::new(a) as Box<dyn GpuAdapter>)
            .collect()
    }

    fn request_adapter(&self, req: AdapterRequest) -> Option<Box<dyn GpuAdapter>> {
        self.request_metal_adapter_with_pref(req.power)
            .map(|a| Box::new(a) as Box<dyn GpuAdapter>)
    }
}

/// `isLowPower` and `isRemovable` are macOS only; an iOS device has one integrated GPU.
fn is_low_power(device: &Device) -> bool {
    cfg!(target_os = "macos") && device.is_low_power()
}

fn is_removable(device: &Device) -> bool {
    cfg!(target_os = "macos") && device.is_removable()
}

/// One `MTLDevice`. Opening it opens that very device.
pub struct MetalAdapter {
    device: Device,
    info: AdapterInfo,
}

// SAFETY: MTLDevice is documented thread-safe.
unsafe impl Send for MetalAdapter {}
unsafe impl Sync for MetalAdapter {}

impl MetalAdapter {
    fn new(device: Device) -> Self {
        let device_type =
            if shared_memory(&device) || (is_low_power(&device) && !is_removable(&device)) {
                DeviceType::Integrated
            } else {
                DeviceType::Discrete
            };
        let info = AdapterInfo {
            name: device.name().to_string(),
            vendor: APPLE_VENDOR,
            device: (device.registry_id() & 0xffff_ffff) as u32,
            device_type,
            backend: BackendPreference::Metal,
        };
        Self { device, info }
    }

    /// Stable across launches. Save it for a "which GPU" setting. Taken from the IORegistry
    /// entry ID.
    pub fn uuid(&self) -> [u8; 16] {
        let mut id = [0u8; 16];
        id[..4].copy_from_slice(b"MTL\0");
        id[8..].copy_from_slice(&self.device.registry_id().to_le_bytes());
        id
    }

    pub fn open_metal(&self, req: DeviceRequest) -> Result<MetalDevice> {
        let video = (req.required | req.optional).contains(Features::VIDEO_DECODE);
        let device = MetalDevice::new(self.device.clone(), video)?;
        let missing = req.required.difference(device.capabilities().features);
        if missing.contains(Features::VIDEO_DECODE) {
            return Err(GpuError::UnsupportedFeatures(Features::VIDEO_DECODE));
        }
        Ok(device)
    }

    pub fn open_graphics(&self, req: DeviceRequest) -> Result<MetalDevice> {
        self.open_metal(req)
    }
}

impl GpuAdapter for MetalAdapter {
    fn info(&self) -> &AdapterInfo {
        &self.info
    }

    fn capabilities(&self) -> HalCapabilities {
        capabilities()
    }

    fn open(&self, req: DeviceRequest) -> Result<Box<dyn GpuDevice>> {
        Ok(Box::new(self.open_metal(req)?))
    }
}
