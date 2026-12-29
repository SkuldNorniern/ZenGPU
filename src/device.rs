use std::env;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::Arc;
use std::time::Duration;

use zengpu_hal::{
    BackendPreference, ComputeCaps, DeviceLimits, Format, FormatCaps, GpuDevice, HalCapabilities,
    MemoryBudget, Point, Result,
};
use zengpu_shader::{DeviceRef, finish};

use crate::instance;

/// A GPU, open for work. Buffers, textures and kernels are made on it.
///
/// A clone is the same device. It closes once the last clone, and the last buffer and kernel made
/// on it, are gone.
#[derive(Clone)]
pub struct Device {
    pub(crate) inner: Arc<dyn GpuDevice>,
}

impl DeviceRef for Device {
    fn shared(&self) -> &Arc<dyn GpuDevice> {
        &self.inner
    }
}

impl Device {
    /// The first GPU that opens, of the backends this build has: Metal, Vulkan, CUDA, HIP. A
    /// software one only where there is no other. To list and choose, see [`crate::Instance`].
    ///
    /// `ZENGPU_BACKEND` in the environment, say `cuda`, takes that backend and no other.
    ///
    /// # Errors
    ///
    /// Tells why each backend was no use.
    pub fn open() -> Result<Self> {
        match env::var("ZENGPU_BACKEND") {
            Ok(name) if !name.is_empty() => Self::open_on(name.parse()?),
            _ => Self::open_on(BackendPreference::Auto),
        }
    }

    /// The first device of `backend`, whatever `ZENGPU_BACKEND` says. `Auto` picks as
    /// [`Self::open`] does. A `--backend` flag of your own parses into [`BackendPreference`].
    ///
    /// # Errors
    ///
    /// Fails if the backend's Cargo feature is off, its driver is missing or it has no device.
    pub fn open_on(backend: BackendPreference) -> Result<Self> {
        if backend != BackendPreference::Auto {
            return instance::open_first(&[backend]);
        }
        instance::open_first(&[
            BackendPreference::Metal,
            BackendPreference::Vulkan,
            BackendPreference::Cuda,
            BackendPreference::Hip,
        ])
    }

    /// Whether the GPU has reached `point`. Never waits.
    pub fn is_done(&self, point: Point) -> Result<bool> {
        self.inner.is_done(point)
    }

    /// Waits until the GPU reaches `point`.
    pub fn wait(&self, point: Point) -> Result<()> {
        self.inner.wait(point, Duration::MAX)
    }

    /// [`Self::wait`] that gives up with `GpuError::Timeout`. The work goes on.
    pub fn wait_timeout(&self, point: Point, timeout: Duration) -> Result<()> {
        self.inner.wait(point, timeout)
    }

    /// Waits for all work started so far, on every queue.
    pub fn finish(&self) -> Result<()> {
        finish(self.raw())
    }

    /// Never `Auto`.
    pub fn backend(&self) -> BackendPreference {
        self.inner.backend()
    }

    pub fn capabilities(&self) -> HalCapabilities {
        self.inner.capabilities()
    }

    pub fn limits(&self) -> DeviceLimits {
        self.inner.limits()
    }

    /// Subgroups, shared memory, cooperative matrices and what else shapes a kernel.
    pub fn compute_caps(&self) -> ComputeCaps {
        self.inner.compute_caps()
    }

    /// What textures of `format` can do.
    pub fn format_caps(&self, format: Format) -> FormatCaps {
        self.inner.format_caps(format)
    }

    /// `None` where the driver does not say.
    pub fn memory_budget(&self) -> Option<MemoryBudget> {
        self.inner.memory_budget()
    }

    /// Gives back memory kept for reuse. Returns the bytes freed.
    pub fn trim_memory(&self) -> u64 {
        self.inner.trim_memory()
    }

    /// Whether the GPU is gone, after a crash or a driver reset. Open a new one.
    pub fn is_lost(&self) -> bool {
        self.inner.is_lost()
    }

    /// What the driver knows of the loss.
    pub fn loss_report(&self) -> Option<String> {
        self.inner.loss_report()
    }

    /// The raw device: handles, [`crate::hal::Op`] lists, memory kinds, transfers, video. It is
    /// the same device, so easy and raw calls mix.
    pub fn raw(&self) -> &dyn GpuDevice {
        &*self.inner
    }

    /// `VulkanDevice` for swapchain, frame-graph, render passes. `None` if not Vulkan.
    #[cfg(feature = "vulkan")]
    pub fn as_vulkan(&self) -> Option<&zengpu_vulkan::VulkanDevice> {
        self.inner.as_any().downcast_ref()
    }

    /// `CpuDevice` for `register_kernel`. `None` if not CPU.
    #[cfg(feature = "cpu")]
    pub fn as_cpu(&self) -> Option<&zengpu_cpu::CpuDevice> {
        self.inner.as_any().downcast_ref()
    }

    /// `CudaDevice`, or `None` if not CUDA.
    #[cfg(feature = "cuda")]
    pub fn as_cuda(&self) -> Option<&zengpu_cuda::CudaDevice> {
        self.inner.as_any().downcast_ref()
    }

    /// `MetalDevice`, or `None` if not Metal.
    #[cfg(feature = "metal")]
    pub fn as_metal(&self) -> Option<&zengpu_metal::MetalDevice> {
        self.inner.as_any().downcast_ref()
    }

    /// `HipDevice`, or `None` if not HIP.
    #[cfg(feature = "hip")]
    pub fn as_hip(&self) -> Option<&zengpu_hip::HipDevice> {
        self.inner.as_any().downcast_ref()
    }
}

impl Debug for Device {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("Device")
            .field("backend", &self.inner.backend())
            .field("capabilities", &self.inner.capabilities())
            .finish_non_exhaustive()
    }
}

#[cfg(all(test, feature = "cpu"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use zengpu_hal::{BackendPreference, GpuError};

    use super::Device;
    use crate::Buffer;

    #[test]
    fn a_named_backend_is_the_one_opened() {
        let device = Device::open_on(BackendPreference::Cpu).unwrap();
        assert_eq!(device.backend(), BackendPreference::Cpu);
        device.finish().unwrap();
        // nothing stands in for a backend that is not there
        let refused = Device::open_on(BackendPreference::Dx12);
        assert!(
            matches!(refused, Err(GpuError::Unsupported(_))),
            "{refused:?}"
        );
    }

    #[test]
    fn parts_of_a_buffer_are_read_and_written_alone() {
        let device = Device::open_on(BackendPreference::Cpu).unwrap();
        let bytes = Buffer::from_slice(&device, &[1u8, 2, 3, 4, 5]).unwrap();
        bytes.write_at(1, &[20, 30]).unwrap();
        assert_eq!(bytes.read().unwrap(), [1, 20, 30, 4, 5]);
        assert_eq!(bytes.read_range(2..4).unwrap(), [30, 4]);
        assert_eq!(bytes.read_range(5..5).unwrap(), []);
        assert!(bytes.write_at(4, &[0, 0]).is_err());
        assert!(bytes.read_range(3..6).is_err());
        assert!(bytes.read_range(6..6).is_err());
    }
}
