#!/usr/bin/env python3
"""CUDA hello-world and vector addition using CuPy."""
import time
import cupy as cp

def main():
    print("CUDA / GPU check")
    print("-" * 40)
    print(f"CuPy version: {cp.__version__}")
    print(f"CUDA runtime: {cp.cuda.runtime.runtimeGetVersion()}")
    props = cp.cuda.runtime.getDeviceProperties(0)
    name = props["name"]
    if isinstance(name, bytes):
        name = name.decode()
    print(f"GPU: {name}")

    hello = cp.asarray([1, 2, 3], dtype=cp.int32)
    print(f"GPU says hello: {hello * 2}")

    kernel_code = r'''
    extern "C" __global__
    void vector_add(const float* a, const float* b, float* c, int n) {
        int i = blockDim.x * blockIdx.x + threadIdx.x;
        if (i < n) c[i] = a[i] + b[i];
    }
    '''
    vector_add = cp.RawKernel(kernel_code, "vector_add")
    n = 1_000_000
    a = cp.arange(n, dtype=cp.float32)
    b = cp.full(n, 2.0, dtype=cp.float32)
    c = cp.empty_like(a)
    threads = 256
    blocks = (n + threads - 1) // threads

    vector_add((blocks,), (threads,), (a, b, c, n))
    cp.cuda.Stream.null.synchronize()  # warm-up
    start = time.perf_counter()
    vector_add((blocks,), (threads,), (a, b, c, n))
    cp.cuda.Stream.null.synchronize()
    elapsed = time.perf_counter() - start

    assert bool(cp.all(c == a + b).item())
    print(f"Vector addition verified: {n:,} elements")
    print(f"Kernel + sync time: {elapsed * 1000:.3f} ms")
    print("CUDA experiment completed.")

if __name__ == "__main__":
    main()
