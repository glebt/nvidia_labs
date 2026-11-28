use cudarc::driver::{CudaDevice, LaunchConfig, Ptx};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let device = CudaDevice::new(0)?;
    println!("Rust CUDA hello world; device 0");

    device.load_ptx(Ptx::from_file("src/vector_add.ptx"), "vector_add_module", &["vector_add"])?;
    let f = device.get_func("vector_add_module", "vector_add")?;

    let n: usize = 1_000_000;
    let a: Vec<f32> = (0..n).map(|x| x as f32).collect();
    let b: Vec<f32> = vec![2.0; n];
    let mut d_a = device.alloc_zeros::<f32>(n)?;
    let mut d_b = device.alloc_zeros::<f32>(n)?;
    let mut d_c = device.alloc_zeros::<f32>(n)?;
    device.htod(&a, &mut d_a)?;
    device.htod(&b, &mut d_b)?;

    let cfg = LaunchConfig {
        grid_dim: (((n as u32) + 255) / 256, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe { f.launch(cfg, (&d_a, &d_b, &mut d_c, n as i32))?; }

    let mut c = vec![0.0f32; n];
    device.dtoh(&mut c, &d_c)?;
    for i in [0, 1, 42, n - 1] {
        assert_eq!(c[i], a[i] + b[i]);
    }
    println!("Vector addition verified: {} elements", n);
    println!("Sample: {} + {} = {}", a[42], b[42], c[42]);
    println!("Rust CUDA experiment completed.");
    Ok(())
}
