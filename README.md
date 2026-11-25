# cuda-transpose

Matrix transpose in CUDA, optimised step by step toward the copy-bandwidth
roofline on an RTX 4060 Laptop (sm_89), benchmarked against cudaMemcpy,
PyTorch and CUTLASS/CuTe.

## Results
(table goes here)

## Method
- Effective bandwidth = 2 * M * N * sizeof(T) / time
- CUDA events, 10 warmup runs, median of 100
- GPU, driver and CUDA version: see results/env.txt
