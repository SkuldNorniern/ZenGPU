use std::env::var;
use std::error::Error;
use std::time::Instant;

use zengpu::{BackendPreference, Buffer, Device, zsl};

zsl! {
    /// Naive f32 SGEMM, one thread per output, 16x16 workgroup.
    ///
    /// A reference for tiled kernels, not a performance target.
    @workgroup_size(16, 16)
    kernel sgemm(
        a: device buffer<f32>,
        b: device buffer<f32>,
        c: device mut buffer<f32>,
        n: u32,
        k: u32,
        id: global_id,
    ) {
        let acc: f32 = 0.0
        for ki in 0..k {
            acc = acc + a[id.y * k + ki] * b[ki * n + id.x]
        }
        c[id.y * n + id.x] = acc
    }
}

fn env_u32(name: &str, default: u32) -> u32 {
    var(name)
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&v| v != 0)
        .unwrap_or(default)
}

fn main() -> Result<(), Box<dyn Error>> {
    let dim = env_u32("ZENGPU_HEAVY_DIM", 1024);
    let reps = env_u32("ZENGPU_HEAVY_REPS", 4);

    let device = match var("ZENGPU_BACKEND")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "vulkan" => Device::open_on(BackendPreference::Vulkan),
        "cuda" => Device::open_on(BackendPreference::Cuda),
        "hip" => Device::open_on(BackendPreference::Hip),
        "metal" => Device::open_on(BackendPreference::Metal),
        _ => Device::open(),
    }?;
    eprintln!("ZenGPU heavy_compute on {:?}", device.backend());

    let m = dim as usize;
    let n = dim as usize;
    let k = dim as usize;
    let gflops_total = 2.0 * m as f64 * n as f64 * k as f64 * reps as f64 / 1e9;
    eprintln!("SGEMM {m}×{k} @ {k}×{n}, {reps} rep(s)  ~{gflops_total:.1} GFLOP");

    let a_data: Vec<f32> = (0..m * k)
        .map(|i| ((i * 17 + 3) % 31) as f32 * 0.125 - 2.0)
        .collect();
    let b_data: Vec<f32> = (0..k * n)
        .map(|i| ((i * 13 + 7) % 29) as f32 * 0.1 - 1.4)
        .collect();

    let a = Buffer::from_slice(&device, &a_data)?;
    let b = Buffer::from_slice(&device, &b_data)?;
    let c = Buffer::new(&device, m * n)?;
    let sgemm = sgemm::kernel(&device)?;
    let args = sgemm::Args {
        a: &a,
        b: &b,
        c: &c,
        n: dim,
        k: dim,
    };
    device.wait(sgemm.run([n, m], args)?)?;

    let start = Instant::now();
    for rep in 0..reps {
        let t = Instant::now();
        device.wait(sgemm.run([n, m], args)?)?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let gflops = 2.0 * m as f64 * n as f64 * k as f64 / (ms * 1e6);
        eprintln!(
            "pass {:>3}/{reps}  {ms:7.1} ms  {gflops:8.1} GFLOP/s",
            rep + 1
        );
    }
    let elapsed = start.elapsed();

    let out = c.read()?;

    let samples = [(0, 0), (m / 3, n / 3), (m / 2, n / 2), (m - 1, n - 1)];
    for (row, col) in samples {
        let expected: f32 = (0..k)
            .map(|i| a_data[row * k + i] * b_data[i * n + col])
            .sum();
        let got = out[row * n + col];
        let err = (got - expected).abs() / expected.abs().max(1.0);
        if err.is_nan() || err > 0.01 {
            return Err(
                format!("SGEMM mismatch [{row},{col}]: got {got}, expected {expected}").into(),
            );
        }
    }

    let total_gflops = gflops_total / elapsed.as_secs_f64();
    eprintln!(
        "SGEMM OK  {reps}×({m}×{k} @ {k}×{n}) in {elapsed:?}  ({total_gflops:.1} GFLOP/s avg)"
    );

    Ok(())
}
