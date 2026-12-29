//! Vector add: upload, run a kernel, read back.

use std::error::Error;

use zengpu::{AdapterRequest, Buffer, Instance, zsl};

zsl! {
    @workgroup_size(256)
    kernel add(a: device buffer<f32>, b: device buffer<f32>, out: device mut buffer<f32>, id: global_id) {
        let i = id.x
        out[i] = a[i] + b[i]
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let instance = Instance::builder().vulkan().build();
    let adapter = instance
        .request_adapter(AdapterRequest::default())
        .ok_or("no Vulkan adapter")?;
    eprintln!("ZenGPU compute: {}", adapter.info().name);
    let device = adapter.open_default()?;

    const N: usize = 1000;
    let a: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..N).map(|i| 100.0 * i as f32).collect();

    let add = add::kernel(&device)?;
    let (a_gpu, b_gpu) = (
        Buffer::from_slice(&device, &a)?,
        Buffer::from_slice(&device, &b)?,
    );
    let out = Buffer::new(&device, N)?;
    add.run(
        N,
        add::Args {
            a: &a_gpu,
            b: &b_gpu,
            out: &out,
        },
    )?;

    // waits for the kernel
    let out = out.read()?;
    if let Some(i) = (0..N).find(|&i| out[i] != a[i] + b[i]) {
        return Err(format!("[{i}]: got {}, expected {}", out[i], a[i] + b[i]).into());
    }
    eprintln!("vec_add OK: {N} elements correct");
    Ok(())
}
