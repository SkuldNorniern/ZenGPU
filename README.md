# ZenGPU

Early GPU runtime for Rust: one device model for graphics and compute,
and ZSL, a Rust-flavoured shader language that compiles to every backend.

> Early API. Check the backend status below before enabling optional paths.

Resource handles preserve a process-unique table identity as well as their slot
and generation. Handles from another device, including a replacement device,
are rejected. Keep the complete typed handle in wrappers; code that reconstructs
one must use `Handle::from_owned_parts(index, generation, owner)`.
`Handle::from_parts` now creates an invalid, unowned sentinel. Raw bindless slot
indices in `Bindings` remain local to the submitting device.

Built-in array and BLAS operations validate contiguous layouts and buffer
capacity before recording, and recheck full handles before submission. An
`OpList` must run on its pool's underlying device. Custom HAL implementations
must provide the nonblocking `GpuDevice::buffer_size` query to use these
helpers. Raw slot-based dispatches can opt into full-handle checks with
`OpList::require_buffer`.

## Quick Start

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

One `zsl!` gives SPIR-V, HIP, CUDA and MSL; `ZslShader::for_backend` picks one.
`zengpu::native` names the platform's graphics backend (Metal on macOS, Vulkan elsewhere) and `native::shader` picks its artifact.

## Support

| Backend | Graphics | Compute | Platforms |
| --- | --- | --- | --- |
| Vulkan 1.2 (`vulkan`, default) | yes | yes | Windows, Linux, macOS via MoltenVK |
| Metal (`metal`, default) | yes | yes | macOS |
| HIP/ROCm (`hip`) | no | yes | Linux |
| CUDA (`cuda`) | no | yes | Linux, Windows |
| CPU (`cpu`) | no | yes | all, for conformance tests |

GPU image codec calls are reserved through `image_codec_caps`, `decode_image`
and `encode_image`. Every current backend reports no codec support and returns
`Unsupported`; there is no implicit CPU codec fallback.

Vulkan decodes progressive 8-bit H.264 on the GPU: ask for `Features::VIDEO_DECODE`,
then `create_video_decoder` and `decode_video` write each picture into an `R8Unorm`
and an `Rg8Unorm` texture. Other backends report no video support.

Other features: `compute` (default) for device arrays, pooling and
elementwise kernels. GEMM and other BLAS routines live in the ZenBLAS repo.

HIP loads ROCm at run time, so building needs no ROCm and an app built with
`hip` still starts where ROCm is missing (the backend then has no adapters).
It needs ROCm 5.0 or newer at run time and compiles kernels with hipRTC for the exact
gfx target, so RDNA 1 (RX 5000), RDNA 2 laptop parts and other GPUs missing
from AMD's support list run without `HSA_OVERRIDE_GFX_VERSION`. On RDNA 1/2 it
sets `HSA_ENABLE_SDMA=0` before `hipInit` unless you set it yourself or set
`ZENGPU_HIP_NO_ENV_WORKAROUNDS=1`. Peer-to-peer copies are on for CDNA and off
for consumer RDNA; `ZENGPU_HIP_P2P=1` or `0` overrides that.
Set `DeviceRequest::pipeline_cache_path` to keep compiled HIP kernels in
`<path>.hip/`: a kernel then loads in under a millisecond instead of the
~250 ms hipRTC takes.
Waiting threads poll for 200 us, then block rather than spin
(`ZENGPU_HIP_SYNC=spin`, `yield` or `block` picks HIP's wait mode; `block` is
the default). Freed buffers are cached per device for reuse, and the
rest are released on a background thread, so destroying a buffer never
waits for running kernels.

For transfers into caller-owned host memory, use `allocate_host_buffer(size)`, then
`upload(cycle_id, buffer, offset, host)` or `download(cycle_id, buffer, offset, host)`.
HIP allocates zeroed pinned memory with `hipHostMalloc`; check `host.is_pinned()`.
Each call transfers the whole host allocation. The returned `HostTransfer` supports
nonblocking `poll()` and timed `wait()`. `into_host()` waits if needed and returns
the same allocation, ready for all-reduce or another transfer. Dropping a pending
transfer waits; forgetting it retains its storage, so DMA cannot outlive the memory.
An ordinary `Box<Vec<u8>>` is also accepted through `HostBuffer`.

HIP transfers use the existing nonblocking upload/download streams. They wait on
an event recorded on main compute at the call, plus buffer hazards from either
compute queue. Later compute touching the buffer waits for the copy. Queue a
gradient download as soon as its producing work is submitted, then submit the
remaining independent backward kernels to overlap them. Compute submitted before
the download is part of its dependency and finishes first. The older
`submit_read_buffer` also uses the download stream, ordered by buffer hazards.
Vulkan and CUDA currently use synchronous copies and ordinary host allocations
through the same new API; CUDA's Driver API context/submission implementation is
separate from HIP's runtime implementation.

`signal_ticket()` records main-compute completion without synchronizing the device.
Save the `QueueTicket`, call `poll_ticket(ticket)` for a nonblocking status or
`wait_ticket(ticket, timeout)` for a host wait. Later work does not delay the ticket.
Independent async compute uses the ticket returned by `submit_compute_async`;
transfers use their own `HostTransfer`. Keep the submission handles alive until
they finish: dropping a pending HIP submission waits. These methods are available
on both `Device` and `GpuDevice`; tickets belong to their issuing device.

HIP's free reaper is owned by each device and its staging pools. The last owner
closes the queue, drains every deferred free, and joins the worker before returning.
Peer staging is released before device teardown finishes, including when a
readback lease outlives the device handle.

Run the 64 MiB copy/compute overlap measurement alone on an idle HIP GPU:

```sh
timeout 120s cargo test -j4 -p zengpu-hip transfer_lane_overlap_64mib -- --ignored --nocapture --test-threads=1
```

It prints median copy-only, compute-only, combined, maximum and sum timings, and
checks that the combined time is below the serial sum. The test skips without HIP.

ZSL covers compute, vertex and fragment shaders: bindless buffers
(`u32`/`i32`/`f32`/`bf16`/`f16`), push constants, vectors and matrices,
`if`/`for`, shared memory, atomics, subgroup and workgroup reductions.
Graphics adds swizzles, constant arrays, `vertex_index`/`frag_coord`, bindless
texture sampling, `discard` and dual-source output. Clip space is Vulkan's (+y down) on every backend; MSL output flips y to match.

Cooperative matrix tiles use `frag<T, 16, 16, a>` / `frag<T, 16, 16, b>` with
`T` = `f16`, `bf16`, `f32` or `i8`. Matching floating operands accumulate into
`frag<f32, 16, 16, acc>`; `i8` operands accumulate into `frag<i32, 16, 16, acc>`.
For buffers `a`, `b` of type `buffer<bf16>` and `out` of type `mut buffer<f32>`:

```text
let fa: frag<bf16, 16, 16, a> = frag_load_a(a, 0, 16)
let fb: frag<bf16, 16, 16, b> = frag_load_b(b, 0, 16)
let acc: frag<f32, 16, 16, acc> = mma(fa, fb, frag_zero_acc())
frag_store(out, 0, 16, acc)
```

`bf16` fragments load bits directly from bf16 buffers or shared arrays. Element
access uses f32; `frag_set` rounds to bf16 using round-to-nearest-even.
They support HIP gfx12 wave32 (RDNA4) and CUDA sm_80+ WMMA. SPIR-V and MSL
currently report unsupported bf16 fragments. bf16 accumulators are unsupported.

A kernel may bind one host buffer to two params of different element types
(for example `buffer<f16>` and `buffer<u32x4>`). The backends do not track that
aliasing, so put a `barrier()` between a write through one param and a read
through the other. A `view` declared in a kernel body (`view v: array<u32x4> = s`)
reinterprets shared array `s` as `u32`, `u32x2` or `u32x4` elements over the same
bytes. On Vulkan that needs `VK_KHR_workgroup_memory_explicit_layout`.

`f64` is a compute scalar, local, shared and `buffer<f64>` element type on HIP, CUDA
and Vulkan. Write literals as `1.5f64` and convert with `f64(x)`, `f32(x)`, `i32(x)`,
`u32(x)` or `u64(x)`; `f64` never mixes with another type implicitly. Arithmetic,
comparisons, `fma`, `abs`, `sign`, `min`, `max`, `clamp`, `mix`, `floor`, `ceil`,
`fract`, `round_even`, `sqrt`, `rsqrt`, `exp`, `log`, `pow` and `tanh` take `f64`;
HIP and CUDA also take the trigonometric builtins, which Vulkan refuses. Push
constants, atomics, subgroup and workgroup reductions have no `f64` form, and Metal
refuses `f64`. Vulkan needs `shaderFloat64` (`Features::FLOAT64`) and returns
`GpuError::UnsupportedFeatures` without it. Vulkan reads `f64` buffers as two words of
the `u32` table and computes `exp`, `log`, `pow` and `tanh` in software, within a few ulp.

Limits: no structs, modules or recursion in ZSL yet. Asynchronous transfer
support and built-in kernel dtypes vary by backend; CUDA supports
submission-based uploads and readbacks. Vulkan stores `bf16`/`f16` buffers
as packed 32-bit words.

## Examples

```bash
cargo run --example vec_add
cargo run --example cube
cargo run --release --features hip --example heavy_compute
```

More in [`examples/`](examples/).

## Crates

Depend on `zengpu`. Subcrates: `zengpu-hal` (types and traits), one per
backend (`zengpu-vulkan`, `-metal`, `-hip`, `-cuda`, `-cpu`),
`zengpu-compute`, `zengpu-shader` and `zengpu-zsl` (shaders),
`zengpu-spv` (SPIR-V checks).

## Building

Rust 1.88+. Vulkan needs a driver with descriptor indexing.

Metal needs nothing extra. For Vulkan on macOS:

```sh
brew install vulkan-loader molten-vk
```

Before publishing Metal support, run the offscreen graphics and transfer
regressions on a real Mac. This mode fails if no Metal adapter opens and prints
the selected adapter:

```sh
ZENGPU_REQUIRE_METAL=1 cargo test -p zengpu-metal graphics_tests -- --test-threads=1 --nocapture
```

## License

[Apache-2.0](LICENSE).
