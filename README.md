# ZenGPU

GPU runtime for Rust: one device model for graphics and compute, and ZSL, a Rust-flavoured shader
language that compiles to every backend.

> Early. The API still changes between versions.

## Quick start

```toml
[dependencies]
zengpu = "0.2.0"
```

```rust,ignore
use zengpu::{Buffer, Device, zsl};

zsl! {
    @workgroup_size(256)
    kernel scale(src: device buffer<f32>, dst: device mut buffer<f32>, k: f32, id: global_id) {
        dst[id.x] = src[id.x] * k
    }
}

let device = Device::open()?;
let src = Buffer::from_slice(&device, &input)?;
let dst = Buffer::new(&device, input.len())?;
let scale = scale::kernel(&device)?;
scale.run(input.len(), scale::Args { src: &src, dst: &dst, k: 2.0 })?;
let output = dst.read()?;
```

The same code runs on every backend: `zsl!` compiles each kernel to SPIR-V, HIP, CUDA and MSL, and
`Device::open` takes the first GPU it finds. `ZENGPU_BACKEND=cuda` in the environment makes it take
that backend, `Device::open_on` names one in code, and `Instance` lists them all. Raw work goes
through the same device, so it follows the same choice.

- **`Buffer`, `Texture`, `Image`** free themselves, and wait for the GPU by themselves.
- **`Batch`** puts many kernel calls in one submit.
- **`SharedRing`** draws frames in one process and shows them in another.
- **`zengpu::hal`** is the raw layer below: handles, op lists, queues. `device.raw()` leads there.
- **`zengpu::native`** draws, with the platform's own backend.

## Backends

| Backend | Graphics | Compute | Platforms |
| --- | --- | --- | --- |
| Vulkan 1.2 (`vulkan`, default) | yes | yes | Windows, Linux, macOS via MoltenVK |
| Metal (`metal`, default) | yes | yes | macOS |
| HIP/ROCm (`hip`) | no | yes | Linux |
| CUDA (`cuda`) | no | yes | Linux, Windows |
| CPU (`cpu`) | no | yes | all, for conformance tests |

`compute` (default) adds device arrays, pooling and elementwise kernels. GEMM and other BLAS
routines are in ZenBLAS.

- **Video:** Vulkan and Metal (VideoToolbox) decode H.264 (progressive, 8-bit), VP9 and AV1 (8 and 10-bit) on the GPU (`Features::VIDEO_DECODE`). Each codec is a feature (`h264`, `vp9`, `av1`, all in `video`, default), and a build without one leaves its code out.
- **HIP:** needs ROCm 5.0 or newer at run time, none to build. Its switches are in the
  `zengpu-hip` docs.
- **ZSL:** compute, vertex and fragment shaders, with subgroups, atomics, `f16`, `bf16`, `f64` and
  cooperative matrices. Rust structs with `#[derive(ZslType)]` are types there too. No modules or
  recursion yet. What each backend takes is in the `zengpu-shader` docs.
- **Index checks:** with the `index-checks` feature a kernel that leaves a buffer is an error, as
  `` kernel `fall`: `all[1007]` is past its 1000, in thread [7, 0, 0] ``. For debugging; off, it costs
  nothing.

## Examples

```sh
cargo run --example vec_add
cargo run --example cube
cargo run --release --features hip --example heavy_compute
```

More in [`examples/`](examples/).

## Building

Rust 1.88 or newer. Vulkan needs a driver with descriptor indexing, and on macOS
`brew install vulkan-loader molten-vk`. Metal needs nothing extra.

Vulkan validation is off unless asked for, with `ZENGPU_VALIDATION=1` or
`Instance::builder().validation(true)`.

## License

[Apache-2.0](LICENSE)
