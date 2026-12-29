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
use zengpu::{ZslShader, zsl};

const SCALE: ZslShader = zsl!(
    push Push { n: u32, scale: f32 }
    @workgroup_size(64)
    kernel scale(p: Push, src: device buffer<f32>, dst: device mut buffer<f32>, id: global_id) {
        let i = id.x
        if i < p.n {
            dst[i] = src[i] * p.scale
        }
    }
);
```

One `zsl!` gives SPIR-V, HIP, CUDA and MSL, and the device picks one:

```rust,ignore
let pipeline = SCALE.compute_pipeline(&device)?;
device.write_buffer(src, 0, as_bytes(&input))?;
let bindings = CheckedBindings::new().buffer(src).buffer(dst).scalar(n).scalar(2.0f32);
device.dispatch(pipeline, bindings.check(&device)?, [n.div_ceil(64), 1, 1])?;
device.read_buffer_into(dst, 0, as_bytes_mut(&mut output))?;
```

`zengpu::native` is the platform's graphics backend.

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
  cooperative matrices. No structs, modules or recursion yet. What each backend takes is in the
  `zengpu-shader` docs.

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
