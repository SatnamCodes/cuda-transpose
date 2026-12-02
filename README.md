# cuda-transpose

Out-of-place matrix transpose in CUDA, optimised step by step toward the
device-to-device copy bandwidth of an NVIDIA RTX 4060 Laptop GPU (Ada, sm_89).

## Abstract

Matrix transpose does no arithmetic. Its speed depends only on how well it
uses the memory system, which makes it a clean case study in GPU memory access
patterns. We measure three kernels against `cudaMemcpy` (device-to-device),
which moves the same number of bytes with perfectly sequential access and
serves as a practical upper bound. A naive kernel reaches 45% of that bound.
Staging each tile through shared memory raises this to 78%, and removing
shared-memory bank conflicts by padding the tile raises it to 94% at 4096²
(88% at 8192²). For reference, cuBLAS `geam` reaches memcpy speed and
PyTorch's strided copy reaches 53%.

## 1. Problem

Given a row-major matrix `A` of size M×N, compute `B = Aᵀ` (N×M) so that
`B[c][r] = A[r][c]`. Every element is read once and written once, so the
minimum DRAM traffic is `2·M·N·sizeof(T)` bytes. We report **effective
bandwidth**

```
BW = 2 · M · N · sizeof(T) / t
```

and compare it with the bandwidth of a `cudaMemcpy` of the same size. A copy
has the same traffic as a transpose but with no reordering, so it is the
practical ceiling for this hardware. It sits below the theoretical DRAM peak.

## 2. Kernels

All kernels use 32×32 thread blocks, with one thread per element.

**00 Naive** ([src/00_copy.cu](src/00_copy.cu)). Each thread reads `A[y][x]`
and writes `B[x][y]`. Within a warp, `x` varies, so the 32 reads fall in
consecutive addresses (coalesced). The 32 writes, however, are `M` floats
apart, so they touch 32 different memory segments. Write efficiency collapses,
and the run-to-run variance is high.

**01 Tiled** ([src/01_naive.cu](src/01_naive.cu)). The block loads a 32×32 tile
into shared memory with coalesced row reads. After `__syncthreads()`, it reads
the tile by column and writes it out as coalesced rows of `B`. Global memory
traffic is now fully coalesced in both directions. The transpose has moved into
shared memory, where it causes a new problem (§3).

**02 Padded** ([src/02_padded.cu](src/02_padded.cu)). Identical to 01, except
that the tile is declared `float tile[32][33]`. The extra column changes the
row stride from 32 to 33 words and removes the bank conflicts.

**03 cuBLAS** ([src/03_cublas.cu](src/03_cublas.cu)). `cublasSgeam` with
`α = 1, β = 0, op(A) = Aᵀ`. A row-major M×N matrix is the column-major N×M
matrix with leading dimension N, so no data rearrangement is needed.

**PyTorch** ([bench/torch_transpose.py](bench/torch_transpose.py)).
`out.copy_(x.t())` into a preallocated buffer (PyTorch 2.5.1, CUDA 12.1), timed
with the same protocol.

## 3. Shared-memory bank conflicts

Shared memory on sm_89 has 32 banks, each 4 bytes wide. Word `i` lives in bank
`i mod 32`. When several threads of a warp access different words in the same
bank, the accesses are serialised. In both shared-memory kernels, a warp has
consecutive `tx = threadIdx.x` and a fixed `ty = threadIdx.y`.

| Access          | `tile[32][32]`                        | `tile[32][33]`                     |
|-----------------|---------------------------------------|------------------------------------|
| write `[ty][tx]`| bank `(32ty + tx) mod 32 = tx`: none  | bank `(33ty + tx) mod 32`: none    |
| read  `[tx][ty]`| bank `(32tx + ty) mod 32 = ty`: **32-way** | bank `(tx + ty) mod 32`: none |

Without padding, every thread's column read lands in the same bank, so each
read instruction is replayed 32 times. With a stride of 33, which is coprime
to 32, the 32 reads map to 32 distinct banks. The padding costs 32 words
(3%) of extra shared memory per block.

The counters can be checked with Nsight Compute (this needs access to the GPU
performance counters, e.g. via `sudo`):

```
ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum build/01_naive
ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum build/02_padded
```

## 4. Results

Square fp32 matrices from 256² to 8192². Median of 3 process runs, each
reporting the median of 100 timed launches. Effective bandwidth in GB/s:

| Kernel   |   256 |   512 |  1024 |  2048 |  4096 |  8192 |
|----------|------:|------:|------:|------:|------:|------:|
| memcpy   | 128.0 | 407.1 | 804.1 | 620.5 | 227.6 | 227.2 |
| naive    |  51.2 |  70.6 |  77.3 |  79.5 | 101.9 | 102.9 |
| tiled    |  85.3 | 157.5 | 182.0 | 192.8 | 176.2 | 165.7 |
| padded   | 109.2 | 256.0 | 341.3 | 376.6 | 214.9 | 199.0 |
| cuBLAS   | 126.0 | 341.3 | 633.2 | 682.7 | 234.1 | 231.5 |
| PyTorch  |  38.8 | 128.0 | 146.6 | 163.7 | 121.4 | 120.9 |

![Bandwidth vs matrix size](results/sweep.png)

**Two regimes.** The RTX 4060 Laptop has a 32 MiB L2 cache. Up to N = 2048,
the input and output together (2·N²·4 bytes ≤ 32 MiB) fit in L2. Across
repeated launches, the data is then served from cache, and bandwidth exceeds
the DRAM limit (shaded region). From N = 4096 onward, the kernels are bound by
DRAM, and memcpy settles at ~227 GB/s. Only this regime reflects steady-state
transpose performance on large data.

**Bank conflicts dominate in cache.** Inside L2, the padded kernel is about
twice as fast as the tiled kernel (377 vs 193 GB/s at 2048). Once global
memory is no longer the bottleneck, the 32-way shared-memory conflict (§3) is
the main cost. In DRAM the gap narrows to 199 vs 166 GB/s at 8192, but it is
still significant.

![Bandwidth at 8192](results/bandwidth.png)

**Library baselines (DRAM-bound, 8192²).**

| Kernel  | GB/s  | % of memcpy |
|---------|------:|------------:|
| cuBLAS `cublasSgeam` | 231.5 | 102 |
| padded (ours)        | 199.0 |  88 |
| tiled (ours)         | 165.7 |  73 |
| PyTorch `out.copy_(x.t())` | 120.9 | 53 |
| naive (ours)         | 102.9 |  45 |

cuBLAS matches memcpy. Its margin comes from processing several elements per
thread and from wider memory transactions (§7). PyTorch's strided `copy_`
goes through the generic TensorIterator copy path instead of a tiled
transpose kernel, which puts it between our naive and tiled kernels.
The naive kernel varies widely between runs (75–104 GB/s at 4096), because
its scattered writes make it sensitive to DRAM page and cache state.

## 5. Methodology

- Timing uses CUDA events around each launch. Each benchmark does 10 untimed
  warm-up launches, then reports the median of 100 timed launches
  ([include/common.cuh](include/common.cuh)).
- Before timing, every kernel's output is checked element by element against
  the input. The output buffer is first filled with NaN (`0xFF` bytes), so
  elements that are never written are caught.
- The hardware and software environment is recorded in
  [results/env.txt](results/env.txt): RTX 4060 Laptop GPU (8 GB, 45 W),
  driver 580.159.03, CUDA 12.0 toolkit. Laptop clocks vary with temperature
  and power state, so results from a single run should be treated with
  caution.

## 6. Reproducing

```
make                    # builds build/00_copy ... build/03_cublas (links cuBLAS)
build/02_padded 8192    # any binary takes [M [N]], default 4096
python3 bench/plot.py   # size sweep incl. PyTorch -> results/{results.csv,sweep.png,bandwidth.png}
```

## 7. Future work

- Have each thread move several elements (32×8 blocks), to increase the number
  of memory operations in flight.
- Use an XOR-swizzled shared-memory layout as a padding-free alternative.
- Use vectorised (`float4`) global loads and stores.
- Compare against CUTLASS/CuTe.
- Sweep across non-square and non-multiple-of-32 matrix sizes.

## References

1. M. Harris, "An Efficient Matrix Transpose in CUDA C/C++", NVIDIA Developer
   Blog, 2013.
2. NVIDIA, *CUDA C++ Programming Guide*, §"Shared Memory".
3. NVIDIA, *CUDA C++ Best Practices Guide*, §"Coalesced Access to Global Memory".
