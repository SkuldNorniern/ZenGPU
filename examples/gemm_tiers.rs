//! Three GEMM kernels over the same shapes: what tiling and width each buys.
//!
//! One output per thread, then sixteen, then sixteen with the inputs held at half width.
//! Shapes default to a transformer encoder: tokens x hidden @ hidden x projection.
//!
//! ```bash
//! cargo run --release --example gemm_tiers --features vulkan
//! ```

use std::error::Error;
use std::time::Instant;

use zengpu::{Buffer, Device, F16, Point, zsl};

zsl! {
    push P { m: u32, n: u32, k: u32 }

    /// 16x16 threads, one output each: 16x16 per workgroup.
    @workgroup_size(16, 16)
    kernel tiled(a: device buffer<f32>, b: device buffer<f32>, c: device mut buffer<f32>, p: P) {
        shared at: array<f32, 256>
        shared bt: array<f32, 256>
        let lx = local_id().x
        let ly = local_id().y
        let row = group_id().y * 16 + ly
        let col = group_id().x * 16 + lx
        let sum: f32 = 0.0
        let tiles = (p.k + 15) / 16
        for t in 0..tiles {
            let ak = t * 16 + lx
            let bk = t * 16 + ly
            if row < p.m && ak < p.k { at[ly * 16 + lx] = a[row * p.k + ak] } else { at[ly * 16 + lx] = 0.0 }
            if bk < p.k && col < p.n { bt[ly * 16 + lx] = b[bk * p.n + col] } else { bt[ly * 16 + lx] = 0.0 }
            barrier()
            for q in 0..16 {
                sum = sum + at[ly * 16 + q] * bt[q * 16 + lx]
            }
            barrier()
        }
        if row < p.m && col < p.n { c[row * p.n + col] = sum }
    }

    /// 16x16 threads, 4x4 outputs each: 64x64 per workgroup, k stepped 16 at a time.
    ///
    /// Each thread holds its 16 sums in registers and reads 4 a-values and 4 b-values per k, so the
    /// shared tiles are read once for sixteen multiply-adds instead of once for one.
    @workgroup_size(16, 16)
    kernel reg(a: device buffer<f32>, b: device buffer<f32>, c: device mut buffer<f32>, p: P) {
        shared at: array<f32, 1024>
        shared bt: array<f32, 1024>
        let lx = local_id().x
        let ly = local_id().y
        let tid = ly * 16 + lx
        let brow = group_id().y * 64
        let bcol = group_id().x * 64
        let c00: f32 = 0.0
        let c01: f32 = 0.0
        let c02: f32 = 0.0
        let c03: f32 = 0.0
        let c10: f32 = 0.0
        let c11: f32 = 0.0
        let c12: f32 = 0.0
        let c13: f32 = 0.0
        let c20: f32 = 0.0
        let c21: f32 = 0.0
        let c22: f32 = 0.0
        let c23: f32 = 0.0
        let c30: f32 = 0.0
        let c31: f32 = 0.0
        let c32: f32 = 0.0
        let c33: f32 = 0.0
        let tiles = (p.k + 15) / 16
        for t in 0..tiles {
            for j in 0..4 {
                let idx = tid + j * 256
                let r = idx / 16
                let kk = idx % 16
                let gr = brow + r
                let gk = t * 16 + kk
                if gr < p.m && gk < p.k { at[idx] = a[gr * p.k + gk] } else { at[idx] = 0.0 }
                let kk2 = idx / 64
                let cc = idx % 64
                let gk2 = t * 16 + kk2
                let gc = bcol + cc
                if gk2 < p.k && gc < p.n { bt[idx] = b[gk2 * p.n + gc] } else { bt[idx] = 0.0 }
            }
            barrier()
            for q in 0..16 {
                let a0 = at[(ly * 4 + 0) * 16 + q]
                let a1 = at[(ly * 4 + 1) * 16 + q]
                let a2 = at[(ly * 4 + 2) * 16 + q]
                let a3 = at[(ly * 4 + 3) * 16 + q]
                let b0 = bt[q * 64 + lx * 4 + 0]
                let b1 = bt[q * 64 + lx * 4 + 1]
                let b2 = bt[q * 64 + lx * 4 + 2]
                let b3 = bt[q * 64 + lx * 4 + 3]
                c00 = c00 + a0 * b0
                c01 = c01 + a0 * b1
                c02 = c02 + a0 * b2
                c03 = c03 + a0 * b3
                c10 = c10 + a1 * b0
                c11 = c11 + a1 * b1
                c12 = c12 + a1 * b2
                c13 = c13 + a1 * b3
                c20 = c20 + a2 * b0
                c21 = c21 + a2 * b1
                c22 = c22 + a2 * b2
                c23 = c23 + a2 * b3
                c30 = c30 + a3 * b0
                c31 = c31 + a3 * b1
                c32 = c32 + a3 * b2
                c33 = c33 + a3 * b3
            }
            barrier()
        }
        let r0 = brow + ly * 4
        let k0 = bcol + lx * 4
        if r0 + 0 < p.m && k0 + 0 < p.n { c[(r0 + 0) * p.n + k0 + 0] = c00 }
        if r0 + 0 < p.m && k0 + 1 < p.n { c[(r0 + 0) * p.n + k0 + 1] = c01 }
        if r0 + 0 < p.m && k0 + 2 < p.n { c[(r0 + 0) * p.n + k0 + 2] = c02 }
        if r0 + 0 < p.m && k0 + 3 < p.n { c[(r0 + 0) * p.n + k0 + 3] = c03 }
        if r0 + 1 < p.m && k0 + 0 < p.n { c[(r0 + 1) * p.n + k0 + 0] = c10 }
        if r0 + 1 < p.m && k0 + 1 < p.n { c[(r0 + 1) * p.n + k0 + 1] = c11 }
        if r0 + 1 < p.m && k0 + 2 < p.n { c[(r0 + 1) * p.n + k0 + 2] = c12 }
        if r0 + 1 < p.m && k0 + 3 < p.n { c[(r0 + 1) * p.n + k0 + 3] = c13 }
        if r0 + 2 < p.m && k0 + 0 < p.n { c[(r0 + 2) * p.n + k0 + 0] = c20 }
        if r0 + 2 < p.m && k0 + 1 < p.n { c[(r0 + 2) * p.n + k0 + 1] = c21 }
        if r0 + 2 < p.m && k0 + 2 < p.n { c[(r0 + 2) * p.n + k0 + 2] = c22 }
        if r0 + 2 < p.m && k0 + 3 < p.n { c[(r0 + 2) * p.n + k0 + 3] = c23 }
        if r0 + 3 < p.m && k0 + 0 < p.n { c[(r0 + 3) * p.n + k0 + 0] = c30 }
        if r0 + 3 < p.m && k0 + 1 < p.n { c[(r0 + 3) * p.n + k0 + 1] = c31 }
        if r0 + 3 < p.m && k0 + 2 < p.n { c[(r0 + 3) * p.n + k0 + 2] = c32 }
        if r0 + 3 < p.m && k0 + 3 < p.n { c[(r0 + 3) * p.n + k0 + 3] = c33 }
    }

    /// Same shape as `REG`, with the two inputs held as f16 and the sums kept in f32.
    ///
    /// Halving the weights halves what crosses memory and what the card must hold; the sums stay f32
    /// so the error does not grow with k.
    @workgroup_size(16, 16)
    kernel reg_f16(a: device buffer<f16>, b: device buffer<f16>, c: device mut buffer<f32>, p: P) {
        shared at: array<f32, 1024>
        shared bt: array<f32, 1024>
        let lx = local_id().x
        let ly = local_id().y
        let tid = ly * 16 + lx
        let brow = group_id().y * 64
        let bcol = group_id().x * 64
        let c00: f32 = 0.0
        let c01: f32 = 0.0
        let c02: f32 = 0.0
        let c03: f32 = 0.0
        let c10: f32 = 0.0
        let c11: f32 = 0.0
        let c12: f32 = 0.0
        let c13: f32 = 0.0
        let c20: f32 = 0.0
        let c21: f32 = 0.0
        let c22: f32 = 0.0
        let c23: f32 = 0.0
        let c30: f32 = 0.0
        let c31: f32 = 0.0
        let c32: f32 = 0.0
        let c33: f32 = 0.0
        let tiles = (p.k + 15) / 16
        for t in 0..tiles {
            for j in 0..4 {
                let idx = tid + j * 256
                let r = idx / 16
                let kk = idx % 16
                let gr = brow + r
                let gk = t * 16 + kk
                if gr < p.m && gk < p.k { at[idx] = a[gr * p.k + gk] } else { at[idx] = 0.0 }
                let kk2 = idx / 64
                let cc = idx % 64
                let gk2 = t * 16 + kk2
                let gc = bcol + cc
                if gk2 < p.k && gc < p.n { bt[idx] = b[gk2 * p.n + gc] } else { bt[idx] = 0.0 }
            }
            barrier()
            for q in 0..16 {
                let a0 = at[(ly * 4 + 0) * 16 + q]
                let a1 = at[(ly * 4 + 1) * 16 + q]
                let a2 = at[(ly * 4 + 2) * 16 + q]
                let a3 = at[(ly * 4 + 3) * 16 + q]
                let b0 = bt[q * 64 + lx * 4 + 0]
                let b1 = bt[q * 64 + lx * 4 + 1]
                let b2 = bt[q * 64 + lx * 4 + 2]
                let b3 = bt[q * 64 + lx * 4 + 3]
                c00 = c00 + a0 * b0
                c01 = c01 + a0 * b1
                c02 = c02 + a0 * b2
                c03 = c03 + a0 * b3
                c10 = c10 + a1 * b0
                c11 = c11 + a1 * b1
                c12 = c12 + a1 * b2
                c13 = c13 + a1 * b3
                c20 = c20 + a2 * b0
                c21 = c21 + a2 * b1
                c22 = c22 + a2 * b2
                c23 = c23 + a2 * b3
                c30 = c30 + a3 * b0
                c31 = c31 + a3 * b1
                c32 = c32 + a3 * b2
                c33 = c33 + a3 * b3
            }
            barrier()
        }
        let r0 = brow + ly * 4
        let k0 = bcol + lx * 4
        if r0 + 0 < p.m && k0 + 0 < p.n { c[(r0 + 0) * p.n + k0 + 0] = c00 }
        if r0 + 0 < p.m && k0 + 1 < p.n { c[(r0 + 0) * p.n + k0 + 1] = c01 }
        if r0 + 0 < p.m && k0 + 2 < p.n { c[(r0 + 0) * p.n + k0 + 2] = c02 }
        if r0 + 0 < p.m && k0 + 3 < p.n { c[(r0 + 0) * p.n + k0 + 3] = c03 }
        if r0 + 1 < p.m && k0 + 0 < p.n { c[(r0 + 1) * p.n + k0 + 0] = c10 }
        if r0 + 1 < p.m && k0 + 1 < p.n { c[(r0 + 1) * p.n + k0 + 1] = c11 }
        if r0 + 1 < p.m && k0 + 2 < p.n { c[(r0 + 1) * p.n + k0 + 2] = c12 }
        if r0 + 1 < p.m && k0 + 3 < p.n { c[(r0 + 1) * p.n + k0 + 3] = c13 }
        if r0 + 2 < p.m && k0 + 0 < p.n { c[(r0 + 2) * p.n + k0 + 0] = c20 }
        if r0 + 2 < p.m && k0 + 1 < p.n { c[(r0 + 2) * p.n + k0 + 1] = c21 }
        if r0 + 2 < p.m && k0 + 2 < p.n { c[(r0 + 2) * p.n + k0 + 2] = c22 }
        if r0 + 2 < p.m && k0 + 3 < p.n { c[(r0 + 2) * p.n + k0 + 3] = c23 }
        if r0 + 3 < p.m && k0 + 0 < p.n { c[(r0 + 3) * p.n + k0 + 0] = c30 }
        if r0 + 3 < p.m && k0 + 1 < p.n { c[(r0 + 3) * p.n + k0 + 1] = c31 }
        if r0 + 3 < p.m && k0 + 2 < p.n { c[(r0 + 3) * p.n + k0 + 2] = c32 }
        if r0 + 3 < p.m && k0 + 3 < p.n { c[(r0 + 3) * p.n + k0 + 3] = c33 }
    }
}

/// Milliseconds one run takes, the mean of five after a first.
fn time(device: &Device, run: impl Fn() -> zengpu::Result<Point>) -> zengpu::Result<f64> {
    const REPS: u32 = 5;
    device.wait(run()?)?;
    let start = Instant::now();
    for _ in 0..REPS {
        device.wait(run()?)?;
    }
    Ok(start.elapsed().as_secs_f64() * 1e3 / f64::from(REPS))
}

fn main() -> Result<(), Box<dyn Error>> {
    let device = Device::open()?;
    let mut failed = 0usize;
    eprintln!("on {:?}\n", device.backend());
    let tiled = tiled::kernel(&device)?;
    let reg = reg::kernel(&device)?;
    let reg_f16 = reg_f16::kernel(&device)?;

    for (m, k, n, what) in [
        (4096usize, 768usize, 2304usize, "Wqkv/Wi  4096tok"),
        (4096, 768, 768, "Wattn-o  4096tok"),
        (4096, 1152, 768, "Wffn-o   4096tok"),
        (8192, 768, 2304, "Wqkv/Wi  8192tok"),
    ] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17 + 3) % 31) as f32 * 0.125 - 2.0)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| ((i * 13 + 7) % 29) as f32 * 0.1 - 1.4)
            .collect();
        let half = |values: &[f32]| values.iter().copied().map(F16::from).collect::<Vec<_>>();
        let (a_half, b_half) = (
            &Buffer::from_slice(&device, &half(&a))?,
            &Buffer::from_slice(&device, &half(&b))?,
        );
        let (a_full, b_full) = (
            &Buffer::from_slice(&device, &a)?,
            &Buffer::from_slice(&device, &b)?,
        );
        let c = &Buffer::new(&device, m * n)?;
        let groups = |side: usize| [n.div_ceil(side), m.div_ceil(side)];
        let (rows, cols, depth) = (m as u32, n as u32, k as u32);

        for label in ["tiled 1x1", "reg   4x4", "reg   4x4 f16"] {
            let ms = match label {
                "tiled 1x1" => time(&device, || {
                    let args = tiled::Args {
                        a: a_full,
                        b: b_full,
                        c,
                        m: rows,
                        n: cols,
                        k: depth,
                    };
                    tiled.run_groups(groups(16), args)
                })?,
                "reg   4x4" => time(&device, || {
                    let args = reg::Args {
                        a: a_full,
                        b: b_full,
                        c,
                        m: rows,
                        n: cols,
                        k: depth,
                    };
                    reg.run_groups(groups(64), args)
                })?,
                _ => time(&device, || {
                    let args = reg_f16::Args {
                        a: a_half,
                        b: b_half,
                        c,
                        m: rows,
                        n: cols,
                        k: depth,
                    };
                    reg_f16.run_groups(groups(64), args)
                })?,
            };
            let gf = 2.0 * m as f64 * n as f64 * k as f64 / (ms * 1e6);

            let out = c.read()?;
            let mut worst = 0.0f64;
            for (row, col) in [
                (0usize, 0usize),
                (m / 3, n / 3),
                (m / 2, n / 2),
                (m - 1, n - 1),
            ] {
                let want: f32 = (0..k).map(|i| a[row * k + i] * b[i * n + col]).sum();
                let got = out[row * n + col];
                let err = ((got - want).abs() / want.abs().max(1.0)) as f64;
                // A NaN counts as the worst error, not none.
                worst = worst.max(if err.is_nan() { f64::INFINITY } else { err });
            }
            let bound = if label.ends_with("f16") { 0.05 } else { 0.01 };
            let ok = if worst < bound {
                "ok"
            } else {
                failed += 1;
                "MISMATCH"
            };
            eprintln!("  {what}  {label:<14} {ms:7.2} ms {gf:8.1} GFLOP/s  {ok} (err {worst:.1e})");
        }
        eprintln!();
    }
    if failed > 0 {
        return Err(format!("{failed} gemm runs gave wrong results").into());
    }
    Ok(())
}
