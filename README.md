# last-kernel

Machine code at the hardware limit, one job at a time. First chip: NVIDIA SM120.

Machine code for NVIDIA SM120 (RTX PRO 6000 Blackwell), float32. Every kernel here was
emitted directly as instruction words, with no compiler in between, and ran bit-exact on
hardware against a CPU reference computing the same fused multiply-add order.

Each kernel ships as a loadable `.cubin` and its `nvdisasm -hex` listing (`.sass`).
The entry symbol is `mm` in every file.

## Results

Cold cache, float32, minimum of five launches. Times in µs.

| Job | Shape | last-kernel | Best library | Speedup | Bandwidth used |
|:--|:--|--:|:--|--:|--:|
| Batched matmul | 8×8 × 1,398,101 | **703.9** | 803.7 JAX | 1.14× | 85.1% |
| Batched matmul | 4×4 × 5,592,405 | **719.7** | 807.7 JAX | 1.12× | 83.3% |
| GEMV | 4096 × 4096 | **56.0** | 62.3 MAGMA | 1.11× | 66.9% |
| GEMM | 20480 × 8 × 20480 | **1,077.7** | 1,078.6 MAGMA | 1.00× | 86.9% |

*Bandwidth used* = bytes the job must move ÷ time, as a share of the card's rated 1,792 GB/s.
Time runs from launch to the end of `cuCtxSynchronize`; the L2 cache is flushed before each launch.

cuBLAS on the same runs: 1,973.8 (8×8), 7,244.5 (4×4), 72.0 (GEMV).

## Files

| File | Grid | Block | Params |
|:--|--:|--:|:--|
| `kernels/batched8x8.cubin` | 60,787 × 1 | 184 | C, A, B |
| `kernels/batched4x4.cubin` | 21,931 × 1 | 255 | C, A, B |
| `kernels/gemv4096.cubin` | 512 × 1 | 128 | y, A, x |
| `kernels/gemm20480x8.cubin` | 20 × 5,120 | 256 | C, A, B |
| `kernels/gemm20480x8-strided.cubin` | 80 × 2,560 | 32 | C, A, B |

All matrices row-major and packed. Entry symbol `mm`, no shared memory.
The strided GEMM ran 1,071.5 µs in a separate session (87.4%), where the first GEMM ran 1,076.2.

## Where these lose

- Compute-bound GEMM (4096×128×4096): CUTLASS is about 3× faster. Nothing here uses
  shared memory or tensor cores.
- Warm cache: `gemv4096` is slightly slower than MAGMA (23,529 vs 22,638 ns), and the
  20480×8 GEMM narrowly loses to MAGMA (1,105,045 vs 1,103,698 ns).
- Only the exact shapes above. The kernels are loop-free and specialised to their size.

## Arithmetic

Batched and GEMM kernels compute each output cell as a fused multiply-add chain over k in
ascending order, bit-identical to a CPU `fmaf` loop in the same order. The GEMV kernel
uses a fixed summation tree, visible in the listing. Results are deterministic: same bits on
every run.
