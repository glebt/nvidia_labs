# Lab 01 — CUDA

GPU availability, CUDA execution, and vector addition using Python (CuPy) and Rust (cudarc).

## Prerequisites
- Brev CLI installed and authenticated (`brev login`)
- Brev GPU instance with CUDA toolkit / `nvcc` available
- Python 3 and Rust (Rust is installed by the startup script)

## Create the sandbox
From this directory:

```bash
./scripts/create.sh
```
Defaults: instance `nvidialab-cuda`, GPU filter `L40S`. Override:

```bash
./scripts/create.sh my-cuda-lab A100
```
The startup script installs Rust and CuPy, and checks CUDA tools. It does not copy this repository into the instance; copy or clone the lab into `~/workspace` after connecting.

## Python
```bash
python3 python/cuda_hello.py
```

## Rust
```bash
cd rust
nvcc -ptx -arch=compute_80 vector_add.cu -o src/vector_add.ptx
cargo run
```
Adjust `compute_80` to your GPU's compute capability if needed.

## Suspend
From your local machine:
```bash
./scripts/stop.sh
```
This stops the instance and preserves workspace storage. Storage may still incur charges. Resume with `brev start nvidialab-cuda`.

## Experiment
Both programs compute `C = A + B` on the GPU and verify the result. Try different vector sizes and compare CPU/GPU execution times. GPU launch and transfer overhead can dominate small workloads.
