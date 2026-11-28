# last-kernel

Machine code at the hardware limit, one job at a time. First chip: NVIDIA SM120.

Machine code for NVIDIA SM120 (RTX PRO 6000 Blackwell), float32. Every kernel here was
emitted directly as instruction words, with no compiler in between, and ran bit-exact on
hardware against a CPU reference computing the same fused multiply-add order.

Each kernel ships as a loadable `.cubin` and its `nvdisasm -hex` listing (`.sass`).
The entry symbol is `mm` in every file.

## Kernels

| File | Job | Grid | Block | Params | Cold time (ns) | Best library, same session (ns) |
|---|---|---|---|---|---:|---|
| `batched8x8.cubin` | C = A·B for 1,398,101 row-major 8×8 matrices, packed | 60,787 × 1 | 184 | C, A, B | 703,915 | JAX/XLA 803,706 · MAGMA 826,531 · cuBLAS 1,973,782 |
| `batched4x4.cubin` | C = A·B for 5,592,405 row-major 4×4 matrices, packed | 21,931 × 1 | 255 | C, A, B | 719,681 | JAX/XLA 807,746 · MAGMA 831,117 · cuBLAS 7,244,547 |
| `gemv4096.cubin` | y = A·x, A 4096×4096 row-major | 512 × 1 | 128 | y, A, x | 56,035 | MAGMA 62,329 · cuBLAS 72,046 |
| `gemm20480x8.cubin` | C = A·B, A 20480×8, B 8×20480, C 20480×20480, row-major | 20 × 5120 | 256 | C, A, B | 1,077,675 | MAGMA 1,078,565 |
| `gemm20480x8-strided.cubin` | same as above | 80 × 2560 | 32 | C, A, B | 1,071,547 | (separate session; reference kernel 1,076,204 there) |

Time is wall time from launch to the end of `cuCtxSynchronize`, the minimum of five launches,
with the L2 cache flushed (a separate 1 GiB read) before each launch. Shared memory: none.

## How close to the hardware limit

All five jobs are memory-bound: each must read its inputs and write its output once.

| Kernel | Bytes that must move | Effective rate | Share of the card's rated 1,792 GB/s |
|---|---:|---:|---:|
| `gemm20480x8-strided` | 1,679,032,320 | 1,567 GB/s | 87.4% |
| `gemm20480x8` | 1,679,032,320 | 1,558 GB/s | 86.9% |
| `batched8x8` | 1,073,741,568 | 1,525 GB/s | 85.1% |
| `batched4x4` | 1,073,741,760 | 1,492 GB/s | 83.3% |
| `gemv4096` | 67,141,632 | 1,198 GB/s | 66.9% |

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
