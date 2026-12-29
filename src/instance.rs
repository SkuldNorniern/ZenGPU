use zengpu_hal::{
    AdapterRequest, BackendPreference, DeviceType, GpuError, GpuInstance, Result, WaitPolicy,
};

use crate::adapter::Adapter;
use crate::device::Device;

/// Opens the first hardware adapter of `backends`, else the first software one. Loads no backend
/// past the one it takes.
pub(crate) fn open_first(backends: &[BackendPreference]) -> Result<Device> {
    let mut software = None;
    let mut why = Vec::new();
    for &backend in backends {
        let instance = Instance::builder().backend(backend).build();
        let Some(adapter) = instance.request_adapter(AdapterRequest::default()) else {
            why.push(match instance.unavailable() {
                [(_, error), ..] => format!("{backend:?}: {error}"),
                [] => format!("{backend:?}: no device"),
            });
            continue;
        };
        if adapter.info().device_type == DeviceType::Cpu && backends.len() > 1 {
            software.get_or_insert(adapter);
            continue;
        }
        match adapter.open_default() {
            Ok(device) => return Ok(device),
            Err(error) => why.push(format!("{backend:?}: {error}")),
        }
    }
    match software {
        Some(adapter) => adapter.open_default(),
        None => Err(GpuError::Unsupported(format!(
            "no GPU to open ({})",
            why.join("; ")
        ))),
    }
}

/// The backends to choose a device from, for apps that list or pick adapters. Others take
/// [`Device::open`]. Start with [`Instance::builder()`].
pub struct Instance {
    backends: Vec<Box<dyn GpuInstance>>,
    unavailable: Vec<(BackendPreference, GpuError)>,
}

impl Instance {
    /// Starts composing an [`Instance`]. Add backends with the builder methods, then call
    /// [`InstanceBuilder::build`].
    ///
    /// ```no_run
    /// # use zengpu::Instance;
    /// # #[cfg(feature = "vulkan")] {
    /// let instance = Instance::builder()
    ///     .vulkan_with_surface()
    ///     .build();
    /// # }
    /// ```
    pub fn builder() -> InstanceBuilder {
        InstanceBuilder {
            instance: Instance {
                backends: Vec::new(),
                unavailable: Vec::new(),
            },
            wait: WaitPolicy::default(),
            validation: false,
        }
    }

    /// Backends that were added but could not load, and why.
    pub fn unavailable(&self) -> &[(BackendPreference, GpuError)] {
        &self.unavailable
    }

    /// Adapters from all backends, in registration order.
    pub fn enumerate_adapters(&self) -> Vec<Adapter> {
        self.backends
            .iter()
            .flat_map(|b| b.enumerate_adapters())
            .map(|inner| Adapter { inner })
            .collect()
    }

    /// The first backend, in the order they were added, with an adapter matching `req`, or
    /// `None`. Each backend ranks its own adapters by `req.power`. A backend other than
    /// [`BackendPreference::Auto`] only matches adapters of that backend.
    ///
    /// A software adapter ([`DeviceType::Cpu`], e.g. llvmpipe) is taken only when no backend has
    /// a hardware one, so a Vulkan added first can't hide CUDA behind a CPU rasterizer.
    pub fn request_adapter(&self, req: AdapterRequest) -> Option<Adapter> {
        let mut software = None;
        let matching = self
            .backends
            .iter()
            .filter_map(|b| b.request_adapter(req))
            .filter(|a| req.backend == BackendPreference::Auto || a.info().backend == req.backend);
        for inner in matching {
            if inner.info().device_type != DeviceType::Cpu {
                return Some(Adapter { inner });
            }
            software.get_or_insert(inner);
        }
        software.map(|inner| Adapter { inner })
    }
}

/// Builds an [`Instance`] by explicitly adding backends.
///
/// Every backend is added the same way and in order of preference. One that can't load here, for
/// lack of a driver say, is left out, and [`Instance::unavailable`] tells why:
///
/// ```no_run
/// # use zengpu::Instance;
/// # #[cfg(feature = "vulkan")] {
/// let instance = Instance::builder().vulkan().build();
/// for (backend, error) in instance.unavailable() {
///     eprintln!("{backend:?}: {error}");
/// }
/// # }
/// ```
pub struct InstanceBuilder {
    instance: Instance,
    wait: WaitPolicy,
    #[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
    validation: bool,
}

impl InstanceBuilder {
    /// How backends added after this wait for device work. Backends without a choice ignore it.
    pub fn wait(mut self, wait: WaitPolicy) -> Self {
        self.wait = wait;
        self
    }

    /// Runs Vulkan backends added after this under the Khronos validation layer, if installed. Off
    /// by default in every build. `ZENGPU_VALIDATION=1` or `0` in the environment wins over this.
    pub fn validation(mut self, on: bool) -> Self {
        self.validation = on;
        self
    }

    /// Vulkan with surface and swapchain extensions, for windowed apps. Headless compute uses
    /// [`Self::vulkan`].
    #[cfg(feature = "vulkan")]
    pub fn vulkan_with_surface(self) -> Self {
        let instance = if self.validation {
            zengpu_vulkan::VulkanInstance::new_with_surface_validated()
        } else {
            zengpu_vulkan::VulkanInstance::new_with_surface()
        };
        self.add(BackendPreference::Vulkan, instance)
    }

    /// Headless Vulkan.
    #[cfg(feature = "vulkan")]
    pub fn vulkan(self) -> Self {
        let instance = if self.validation {
            zengpu_vulkan::VulkanInstance::new_validated()
        } else {
            zengpu_vulkan::VulkanInstance::new()
        };
        self.add(BackendPreference::Vulkan, instance)
    }

    /// CUDA. Without a driver it has no adapters.
    #[cfg(feature = "cuda")]
    pub fn cuda(self) -> Self {
        let instance = zengpu_cuda::CudaInstance::with_wait(self.wait);
        self.add(BackendPreference::Cuda, Ok(instance))
    }

    /// Metal. Has no adapters off Apple platforms.
    #[cfg(feature = "metal")]
    pub fn metal(self) -> Self {
        self.add(
            BackendPreference::Metal,
            Ok(zengpu_metal::MetalInstance::new()),
        )
    }

    /// HIP (ROCm).
    #[cfg(feature = "hip")]
    pub fn hip(self) -> Self {
        let instance = zengpu_hip::HipInstance::with_wait(self.wait);
        self.add(BackendPreference::Hip, instance)
    }

    /// Adds `backend` by value, headless. One this build has no Cargo feature for counts as
    /// unavailable, and so does `Auto`.
    pub fn backend(self, backend: BackendPreference) -> Self {
        match backend {
            #[cfg(feature = "vulkan")]
            BackendPreference::Vulkan => self.vulkan(),
            #[cfg(feature = "cuda")]
            BackendPreference::Cuda => self.cuda(),
            #[cfg(feature = "metal")]
            BackendPreference::Metal => self.metal(),
            #[cfg(feature = "hip")]
            BackendPreference::Hip => self.hip(),
            #[cfg(feature = "cpu")]
            BackendPreference::Cpu => self.cpu(),
            other => self.unavailable(
                other,
                GpuError::Unsupported("this build is without the backend".into()),
            ),
        }
    }

    /// The CPU reference backend.
    #[cfg(feature = "cpu")]
    pub fn cpu(self) -> Self {
        self.add(BackendPreference::Cpu, Ok(zengpu_cpu::CpuInstance))
    }

    #[allow(dead_code)] // no backend feature, nothing to add
    fn add(
        mut self,
        backend: BackendPreference,
        loaded: Result<impl GpuInstance + 'static>,
    ) -> Self {
        match loaded {
            Ok(instance) => self.instance.backends.push(Box::new(instance)),
            Err(error) => return self.unavailable(backend, error),
        }
        self
    }

    fn unavailable(mut self, backend: BackendPreference, error: GpuError) -> Self {
        log::debug!("zengpu: {backend:?} unavailable: {error}");
        self.instance.unavailable.push((backend, error));
        self
    }

    pub fn build(self) -> Instance {
        self.instance
    }
}

#[cfg(all(test, feature = "metal"))]
mod tests {
    use zengpu_hal::{AdapterRequest, BackendPreference};

    use super::Instance;

    /// A named backend never falls back to another registered backend.
    #[test]
    fn named_backend_only_matches_its_own_adapters() {
        let inst = Instance::builder().metal().build();
        let want = |backend| AdapterRequest {
            backend,
            ..AdapterRequest::default()
        };
        assert!(
            inst.request_adapter(want(BackendPreference::Vulkan))
                .is_none()
        );
        assert!(
            inst.request_adapter(want(BackendPreference::Cuda))
                .is_none()
        );
        if let Some(a) = inst.request_adapter(want(BackendPreference::Auto)) {
            assert_eq!(a.info().backend, BackendPreference::Metal);
            let named = inst.request_adapter(want(BackendPreference::Metal));
            assert!(named.is_some());
        }
    }
}
