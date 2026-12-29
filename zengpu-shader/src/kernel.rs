//! Kernels called by name, with their arguments by name.

use std::array::from_fn;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::marker::PhantomData;
use std::sync::{Arc, OnceLock};

use zengpu_hal::{
    Bindings, DispatchOp, Op, Owned, PipelineHandle, Point, Queue, Result, Scalar, marker,
};

use crate::ZslShader;
#[cfg(feature = "index-checks")]
use crate::checks::{Checked, Report};
use crate::device::{DeviceRef, SharedDevice, invalid};

/// Most scalars one call can pass: more than any backend's push constants hold.
const MAX_SCALARS: usize = 64;

/// What a `zsl!` module says about its kernel. Only generated code implements it.
pub trait KernelDef: 'static {
    type Args<'a>;
    #[doc(hidden)]
    type Bound: Bind;
    const SHADER: ZslShader;
    /// The version that checks its indices.
    #[cfg(feature = "index-checks")]
    #[doc(hidden)]
    const CHECKED: Checked;
    /// Length of each buffer.
    #[cfg(feature = "index-checks")]
    #[doc(hidden)]
    fn lens(args: &Self::Args<'_>) -> Vec<usize>;
    #[doc(hidden)]
    fn bind(args: &Self::Args<'_>, device: &SharedDevice) -> Result<Self::Bound>;
}

/// A kernel each thread of which works alone, so it can run over any number of items.
#[diagnostic::on_unimplemented(
    message = "this kernel only runs as whole workgroups",
    label = "its threads share memory, wait for each other or reduce together",
    note = "call `run_groups` with the number of workgroups"
)]
pub trait ItemKernel: KernelDef {
    /// The kernel with threads past the last item idle. `None` where a workgroup is one thread.
    #[doc(hidden)]
    const EDGE: Option<ZslShader>;
    #[cfg(feature = "index-checks")]
    #[doc(hidden)]
    const CHECKED_EDGE: Option<ZslShader>;
}

/// Slots and scalars of one call.
#[doc(hidden)]
pub struct Bound<const B: usize, const T: usize, const I: usize, const S: usize> {
    pub buffers: [u32; B],
    pub textures: [u32; T],
    pub images: [u32; I],
    pub scalars: [Scalar; S],
}

#[doc(hidden)]
pub trait Bind {
    fn bindings(&self) -> Bindings<'_>;
}

impl<const B: usize, const T: usize, const I: usize, const S: usize> Bind for Bound<B, T, I, S> {
    #[inline]
    fn bindings(&self) -> Bindings<'_> {
        Bindings {
            buffers: &self.buffers,
            textures: &self.textures,
            images: &self.images,
            scalars: &self.scalars,
        }
    }
}

mod sealed {
    #[allow(unnameable_types)]
    pub trait Sealed {}
    impl Sealed for usize {}
    impl Sealed for [usize; 2] {}
    impl Sealed for [usize; 3] {}
}

/// How many items or workgroups to run: `n`, `[x, y]` or `[x, y, z]`.
pub trait Count: sealed::Sealed {
    #[doc(hidden)]
    fn axes(self) -> [usize; 3];
}

impl Count for usize {
    fn axes(self) -> [usize; 3] {
        [self, 1, 1]
    }
}

impl Count for [usize; 2] {
    fn axes(self) -> [usize; 3] {
        [self[0], self[1], 1]
    }
}

impl Count for [usize; 3] {
    fn axes(self) -> [usize; 3] {
        self
    }
}

fn counts(count: impl Count) -> Result<[u32; 3]> {
    let axes = count.axes();
    let mut out = [0; 3];
    for (out, n) in out.iter_mut().zip(axes) {
        *out = u32::try_from(n)
            .map_err(|_| invalid(format!("{axes:?} is more than a kernel can count")))?;
    }
    Ok(out)
}

/// One launch, apart from its arguments.
pub(crate) struct Launch {
    pub pipeline: PipelineHandle,
    pub grid: [u32; 3],
    /// Item counts the edge version takes after the kernel's own scalars.
    pub ends: ([Scalar; 3], usize),
}

impl Launch {
    /// Nothing to run.
    pub fn is_empty(&self) -> bool {
        self.grid.contains(&0)
    }

    pub fn ends(&self) -> &[Scalar] {
        &self.ends.0[..self.ends.1]
    }
}

/// A `zsl!` kernel built for one device, from its module's `kernel(&device)`. Building compiles:
/// keep it.
pub struct Kernel<D: KernelDef> {
    device: SharedDevice,
    pipeline: Owned<marker::Pipeline, SharedDevice>,
    #[cfg(feature = "index-checks")]
    checked: Owned<marker::Pipeline, SharedDevice>,
    /// Built the first time the items do not fill the last workgroup.
    edge: OnceLock<Owned<marker::Pipeline, SharedDevice>>,
    def: PhantomData<fn() -> D>,
}

impl<D: KernelDef> Kernel<D> {
    pub fn new(device: &impl DeviceRef) -> Result<Self> {
        let device = Arc::clone(device.shared());
        Ok(Self {
            pipeline: build(&device, &D::SHADER)?,
            #[cfg(feature = "index-checks")]
            checked: build(&device, const { &D::CHECKED.shader })?,
            edge: OnceLock::new(),
            device,
            def: PhantomData,
        })
    }

    /// Runs one thread for each of `items`: `n`, `[x, y]` or `[x, y, z]`. `global_id` counts
    /// through them, so the kernel needs no bounds check of its own.
    ///
    /// Starts it on the main queue after the work before, and does not wait. A read of a buffer
    /// it writes waits by itself; for anything else wait for the returned point.
    ///
    /// Items that do not fill the last workgroup run a second version of the kernel, built on the
    /// first such call, with one compare per thread.
    pub fn run(&self, items: impl Count, args: D::Args<'_>) -> Result<Point>
    where
        D: ItemKernel,
    {
        self.submit(&self.over_items(items)?, &args)
    }

    /// Runs `groups` whole workgroups, `n`, `[x, y]` or `[x, y, z]`, otherwise as [`Self::run`].
    /// The only way to run a kernel whose threads work together:
    ///
    /// ```compile_fail,E0277
    /// # use zengpu_shader::{DeviceRef, zsl, _zsl_priv::Result};
    /// zsl! {
    ///     @workgroup_size(64)
    ///     kernel total(x: device mut buffer<f32>, id: global_id) {
    ///         x[id.x] = workgroup_reduce_add(x[id.x])
    ///     }
    /// }
    /// # fn f(device: &impl DeviceRef, x: zengpu_shader::Buffer<f32>) -> Result<()> {
    /// total::kernel(device)?.run(64, total::Args { x: &x })?; // needs `run_groups(1, ..)`
    /// # Ok(())
    /// # }
    /// ```
    pub fn run_groups(&self, groups: impl Count, args: D::Args<'_>) -> Result<Point> {
        self.submit(&self.over_groups(groups)?, &args)
    }

    /// For the raw HAL. The pipeline stays owned here.
    pub fn pipeline(&self) -> PipelineHandle {
        *self.pipeline
    }

    /// What calls run.
    fn whole(&self) -> PipelineHandle {
        #[cfg(feature = "index-checks")]
        return *self.checked;
        #[cfg(not(feature = "index-checks"))]
        return *self.pipeline;
    }

    /// Where a call with `args` says what went wrong.
    #[cfg(feature = "index-checks")]
    pub(crate) fn report(&self, args: &D::Args<'_>) -> Result<Report> {
        let checked = const { &D::CHECKED };
        Report::new(&self.device, D::SHADER.name, checked, D::lens(args))
    }

    pub(crate) fn device(&self) -> &SharedDevice {
        &self.device
    }

    pub(crate) fn over_groups(&self, groups: impl Count) -> Result<Launch> {
        Ok(Launch {
            pipeline: self.whole(),
            grid: counts(groups)?,
            ends: ([Scalar::U32(0); 3], 0),
        })
    }

    pub(crate) fn over_items(&self, items: impl Count) -> Result<Launch>
    where
        D: ItemKernel,
    {
        let block = const { D::SHADER.block };
        let items = counts(items)?;
        let mut launch = Launch {
            pipeline: self.whole(),
            grid: from_fn(|axis| items[axis].div_ceil(block[axis])),
            ends: ([Scalar::U32(0); 3], 0),
        };
        let whole = (0..3).all(|axis| items[axis].is_multiple_of(block[axis]));
        if whole || launch.is_empty() {
            return Ok(launch);
        }
        launch.pipeline = self.edge()?;
        for axis in (0..3).filter(|&axis| block[axis] > 1) {
            launch.ends.0[launch.ends.1] = Scalar::U32(items[axis]);
            launch.ends.1 += 1;
        }
        Ok(launch)
    }

    fn edge(&self) -> Result<PipelineHandle>
    where
        D: ItemKernel,
    {
        if let Some(edge) = self.edge.get() {
            return Ok(**edge);
        }
        #[cfg(feature = "index-checks")]
        let edge: &Option<ZslShader> = const { &D::CHECKED_EDGE };
        #[cfg(not(feature = "index-checks"))]
        let edge: &Option<ZslShader> = const { &D::EDGE };
        let Some(shader) = edge else {
            return Ok(self.whole());
        };
        let built = build(&self.device, shader)?;
        // of two threads that build it at once, one keeps its own
        Ok(**self.edge.get_or_init(|| built))
    }

    fn submit(&self, launch: &Launch, args: &D::Args<'_>) -> Result<Point> {
        let bound = D::bind(args, &self.device)?;
        if launch.is_empty() {
            return self.device.submit(Queue::Main, &[], &[]);
        }
        let mut bindings = bound.bindings();
        let mut all = [Scalar::U32(0); MAX_SCALARS + 3];
        let ends = launch.ends();
        if !ends.is_empty() {
            let own = bindings.scalars.len();
            if own > MAX_SCALARS {
                return Err(invalid(format!("{own} scalars in one call")));
            }
            all[..own].copy_from_slice(bindings.scalars);
            all[own..own + ends.len()].copy_from_slice(ends);
            bindings.scalars = &all[..own + ends.len()];
        }
        #[cfg(feature = "index-checks")]
        let report = self.report(args)?;
        #[cfg(feature = "index-checks")]
        let buffers = [bindings.buffers, &[report.slot(&self.device)?]].concat();
        #[cfg(feature = "index-checks")]
        {
            bindings.buffers = &buffers;
        }
        let op = Op::Dispatch(DispatchOp {
            pipeline: launch.pipeline,
            bindings,
            grid: launch.grid,
        });
        let done = self.device.submit(Queue::Main, &[op], &[])?;
        #[cfg(feature = "index-checks")]
        report.check(&self.device, done)?;
        Ok(done)
    }
}

fn build(
    device: &SharedDevice,
    shader: &ZslShader,
) -> Result<Owned<marker::Pipeline, SharedDevice>> {
    let pipeline = shader.compute_pipeline(&**device)?;
    Ok(Owned::new(Arc::clone(device), pipeline))
}

impl<D: KernelDef> Debug for Kernel<D> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("Kernel")
            .field("name", &D::SHADER.name)
            .field("block", &D::SHADER.block)
            .finish_non_exhaustive()
    }
}
