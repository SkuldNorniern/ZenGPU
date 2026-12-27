//! Vector add via bindless compute: upload, dispatch, read back.

use std::error::Error;

use zengpu::{
    AdapterRequest, BufferDesc, BufferUsage, CheckedBindings, Instance, MemoryUsage, ZslShader,
    as_bytes, as_bytes_mut, zsl,
};

const SHADER: ZslShader = zsl!(
    push P { len: u32 }
    @workgroup_size(256)
    kernel add(a: device buffer<f32>, b: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.len {
            out[i] = a[i] + b[i]
        }
    }
);

fn main() -> Result<(), Box<dyn Error>> {
    let inst = Instance::builder().vulkan()?.build();
    let adapter = inst
        .request_adapter(AdapterRequest::default())
        .ok_or("no Vulkan adapter")?;
    eprintln!("ZenGPU compute: {}", adapter.info().name);

    let device = adapter.open_default()?;

    const N: u32 = 1024;
    let size = (N as u64) * 4;
    let buf_desc = BufferDesc {
        size,
        usage: BufferUsage::STORAGE | BufferUsage::READBACK,
        memory: MemoryUsage::Upload,
    };

    let ha = device.create_buffer(buf_desc)?;
    let hb = device.create_buffer(buf_desc)?;
    let hout = device.create_buffer(buf_desc)?;

    let a_data: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let b_data: Vec<f32> = (0..N).map(|i| 100.0 * i as f32).collect();
    device.write_buffer(ha, 0, as_bytes(&a_data))?;
    device.write_buffer(hb, 0, as_bytes(&b_data))?;

    let pipeline = SHADER.compute_pipeline(&device)?;
    let groups = N.div_ceil(SHADER.block[0]);
    // params in the order the kernel declares them
    let bindings = CheckedBindings::new()
        .buffer(ha)
        .buffer(hb)
        .buffer(hout)
        .scalar(N);
    device.dispatch(pipeline, bindings.check(&device)?, [groups, 1, 1])?;

    let mut out = vec![0.0f32; N as usize];
    device.read_buffer_into(hout, 0, as_bytes_mut(&mut out))?;

    let mut errors = 0usize;
    for i in 0..N as usize {
        let expected = a_data[i] + b_data[i];
        let got = out[i];
        if (got - expected).abs() > 1e-4 {
            eprintln!("MISMATCH at [{i}]: got {got}, expected {expected}");
            errors += 1;
            if errors > 10 {
                eprintln!("(more mismatches elided)");
                break;
            }
        }
    }

    if errors == 0 {
        eprintln!("vec_add OK: {N} elements correct");
    } else {
        return Err(format!("{errors} mismatches").into());
    }

    device.destroy_pipeline(pipeline);
    device.destroy_buffer(ha);
    device.destroy_buffer(hb);
    device.destroy_buffer(hout);

    Ok(())
}
