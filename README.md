# cuda-transpose

Out-of-place matrix transpose in CUDA, optimised step by step toward the DRAM
bandwidth limit of an NVIDIA RTX 4060 Laptop GPU (Ada, sm_89), and compared
with cuBLAS and PyTorch.

## Abstract

Matrix transpose does no arithmetic. Its speed depends only on how well it
uses the memory system, which makes it a clean case study in GPU memory access
patterns. We develop four kernels and measure them against the theoretical
DRAM peak (256 GB/s) and against `cudaMemcpy`, which moves the same bytes with
perfectly sequential access. At 4096², a naive kernel reaches 37% of peak.
Staging tiles through shared memory raises this to 64%. Removing shared-memory
bank conflicts by padding raises it to 82%. Having each thread move four
elements raises it to 92%, which matches both `cudaMemcpy` and cuBLAS. At that
point the kernel is limited by DRAM, and no further optimisation of the kernel
can make it meaningfully faster.

## 1. Problem

Given a row-major matrix `A` of size M×N, compute `B = Aᵀ` (N×M) so that
`B[c][r] = A[r][c]`. Every element is read once and written once, so the
minimum DRAM traffic is `2·M·N·sizeof(T)` bytes. We report **effective
bandwidth**

```
BW = 2 · M · N · sizeof(T) / t
```

and compare it with two ceilings:

- **Theoretical DRAM peak: 256 GB/s.** The 4060 Laptop has a 128-bit GDDR6
  bus at 16 Gbps per pin: 128 / 8 × 16 = 256 GB/s.
- **`cudaMemcpy` device-to-device.** This has the same traffic as a transpose,
  with no reordering. It is the practically achievable ceiling, about 228 GB/s
  (89% of peak), because DRAM refresh, read/write bus turnaround and
  row-switching overheads prevent any real access stream from reaching the
  theoretical peak.

## 2. Kernels

**00 Naive** ([src/00_naive.cu](src/00_naive.cu)). 32×32 threads, one element
each. Each thread reads `A[y][x]` and writes `B[x][y]`. Within a warp, `x`
varies, so the 32 reads fall in consecutive addresses (coalesced). The 32
writes, however, are `M` floats apart, so they touch 32 different memory
segments. Write efficiency collapses, and the run-to-run variance is high.

**01 Tiled** ([src/01_tiled.cu](src/01_tiled.cu)). The block loads a 32×32 tile
into shared memory with coalesced row reads. After `__syncthreads()`, it reads
the tile by column and writes it out as coalesced rows of `B`. Global memory
traffic is now fully coalesced in both directions. The transpose has moved into
shared memory, where it causes bank conflicts (§3).

**02 Padded** ([src/02_padded.cu](src/02_padded.cu)). Identical to 01, except
that the tile is declared `float tile[32][33]`. The extra column changes the
row stride from 32 to 33 words and removes the bank conflicts.

**04 Coarsened** ([src/04_coarsened.cu](src/04_coarsened.cu)). The same padded
tile, but 32×8 threads per block, with each thread moving 4 elements (rows `ty`,
`ty+8`, `ty+16`, `ty+24`). Each thread issues four independent loads before it
needs any result, so more memory requests are in flight per thread. The fixed
cost per thread (index arithmetic, bounds checks, `__syncthreads`) is spread
over four elements.

**03 cuBLAS** ([src/03_cublas.cu](src/03_cublas.cu)). `cublasSgeam` with
`α = 1, β = 0, op(A) = Aᵀ`. A row-major M×N matrix is the column-major N×M
matrix with leading dimension N, so no data rearrangement is needed.

**PyTorch** ([bench/torch_transpose.py](bench/torch_transpose.py)).
`out.copy_(x.t())` into a preallocated buffer (PyTorch 2.5.1, CUDA 12.1), timed
with the same protocol.

## 3. Shared-memory bank conflicts

Shared memory on sm_89 has 32 banks, each 4 bytes wide. Word `i` lives in bank
`i mod 32`. When several threads of a warp access different words in the same
bank, the accesses are serialised. In the tiled kernels, a warp has
consecutive `tx = threadIdx.x` and a fixed `ty = threadIdx.y`.

| Access           | `tile[32][32]`                             | `tile[32][33]`                  |
|------------------|--------------------------------------------|---------------------------------|
| write `[ty][tx]` | bank `(32ty + tx) mod 32 = tx`: none       | bank `(33ty + tx) mod 32`: none |
| read  `[tx][ty]` | bank `(32tx + ty) mod 32 = ty`: **32-way** | bank `(tx + ty) mod 32`: none   |

Without padding, every thread's column read lands in the same bank, so each
read instruction is replayed 32 times. With a stride of 33, which is coprime
to 32, the 32 reads map to 32 distinct banks. The padding costs 32 words
(3%) of extra shared memory per block.

**Measured counters (Nsight Compute, 4096²).** Reading the GPU performance
counters requires admin rights on this machine, so run:

```
sudo bench/ncu_bank_conflicts.sh      # writes results/ncu_bank_conflicts.txt
```

| Kernel     | shared ld bank conflicts | shared st bank conflicts | DRAM % of peak |
|------------|-------------------------:|-------------------------:|---------------:|
| tiled      | _TODO_                   | _TODO_                   | _TODO_         |
| padded     | _TODO_                   | _TODO_                   | _TODO_         |
| coarsened  | _TODO_                   | _TODO_                   | _TODO_         |

Expected values: the tiled kernel loads 4096² floats from shared memory, one
warp instruction per 32 floats. That is 524,288 load instructions, each with
31 extra bank conflicts, so about 16.3 M conflicts. The padded and coarsened
kernels should show approximately 0.

## 4. Results

Square fp32 matrices from 256² to 8192². Median of 5 process runs, each
reporting the median of 100 timed launches. Effective bandwidth in GB/s:

| Kernel    |   256 |   512 |  1024 |  2048 |  4096 |  8192 |
|-----------|------:|------:|------:|------:|------:|------:|
| memcpy    | 128.0 | 409.6 | 764.3 | 565.9 | 227.6 | 198.6 |
| naive     |  51.2 |  70.6 |  77.3 |  79.4 |  93.5 |  88.1 |
| tiled     |  85.3 | 153.8 | 182.0 | 192.8 | 163.4 | 154.0 |
| padded    | 126.0 | 254.0 | 341.3 | 376.6 | 209.0 | 189.0 |
| coarsened | 159.1 | 409.6 | 749.0 | 543.3 | 235.3 | 207.4 |
| cuBLAS    | 121.4 | 341.3 | 630.2 | 608.9 | 234.1 | 202.9 |
| PyTorch   |  39.2 | 128.0 | 146.5 | 163.7 | 120.7 | 115.7 |

![Bandwidth vs matrix size](results/sweep.png)

**Two regimes.** The RTX 4060 Laptop has a 32 MiB L2 cache. Up to N = 2048,
the input and output together (2·N²·4 bytes ≤ 32 MiB) fit in L2. Across
repeated launches, the data is then served from cache, and bandwidth exceeds
the DRAM peak (shaded region). From N = 4096 onward, the kernels are bound by
DRAM. Only this regime reflects steady-state transpose performance on large
data.

**Bank conflicts dominate in cache.** Inside L2, the padded kernel is about
twice as fast as the tiled kernel (377 vs 193 GB/s at 2048). Once global
memory is no longer the bottleneck, the 32-way shared-memory conflict (§3) is
the main cost.

**Coarsening reaches the limit.** In L2, the coarsened kernel tracks memcpy
(749 vs 764 GB/s at 1024). In DRAM, it matches memcpy and cuBLAS at 4096
(235 GB/s, 92% of peak).

![Bandwidth at 4096](results/bandwidth.png)

**DRAM-bound comparison at 4096²** (bar labels in the figure are % of the
256 GB/s peak):

| Kernel                      | GB/s  | % of peak | % of memcpy |
|-----------------------------|------:|----------:|------------:|
| coarsened (ours)            | 235.3 | 92        | 103         |
| cuBLAS `cublasSgeam`        | 234.1 | 91        | 103         |
| memcpy                      | 227.6 | 89        | 100         |
| padded (ours)               | 209.0 | 82        |  92         |
| tiled (ours)                | 163.4 | 64        |  72         |
| PyTorch `out.copy_(x.t())`  | 120.7 | 47        |  53         |
| naive (ours)                |  93.5 | 37        |  41         |

PyTorch's strided `copy_` goes through its generic element-wise copy path
(TensorIterator) instead of a tiled transpose kernel, which puts it between
our naive and tiled kernels.

**Thermal variability at 8192².** In this sweep, memcpy at 8192² measured
199 GB/s, against 227 GB/s in earlier runs. The memory clock was observed at
7001 MHz instead of 8001 MHz, so the laptop GPU had lowered its memory clock
under sustained load. All kernels drop together, so the relative ranking holds.
The 4096² results are the reference numbers.

## 5. Can it be optimised further?

No meaningful further gain is available at large sizes:

1. **The coarsened kernel already matches `cudaMemcpy` and cuBLAS.** A
   transpose cannot move less data than a copy of the same size, so a copy is
   the right ceiling, and the kernel has reached it. The remaining ~8% to the
   256 GB/s peak is DRAM protocol overhead, which also limits memcpy.
2. **Remaining ideas would only help at the margins:**
   - Vectorised `float4` accesses mean fewer, wider memory instructions. That
     helps when the kernel is limited by issuing instructions, which this one
     no longer is.
   - An XOR-swizzled tile saves the 3% of shared memory used by padding. That
     only matters if shared memory limits occupancy, which it does not here
     (4.2 KiB per block).
   - Tuning the block shape (32×16, or 8 elements per thread) could add a few
     percent, mainly at sizes that fit in L2.
3. **Where gains remain:** non-square or very skinny matrices, non-multiple-
   of-32 sizes (the bounds checks add a cost), small matrices where launch
   overhead dominates, and fusing the transpose into a neighbouring kernel so
   that the extra pass over memory disappears altogether.

## 6. Methodology

- Timing uses CUDA events around each launch. Each benchmark does 10 untimed
  warm-up launches, then reports the median of 100 timed launches
  ([include/common.cuh](include/common.cuh)).
- Before timing, every kernel's output is checked element by element against
  the input. The output buffer is first filled with NaN (`0xFF` bytes), so
  elements that are never written are caught. The coarsened kernel is
  additionally checked at 1000², a size that is not a multiple of 32.
- The hardware and software environment is recorded in
  [results/env.txt](results/env.txt): RTX 4060 Laptop GPU (8 GB, 45 W),
  driver 580.159.03, CUDA 12.0 toolkit. Laptop clocks vary with temperature
  and power state (§4).

## 7. Reproducing

```
make                              # builds build/00_naive ... build/04_coarsened
build/04_coarsened 8192           # any binary takes [M [N]], default 4096
python3 bench/plot.py --runs 5    # sweep incl. PyTorch -> results/{results.csv,sweep.png,bandwidth.png}
python3 bench/plot.py --replot    # redraw figures from results/results.csv
sudo bench/ncu_bank_conflicts.sh  # Nsight Compute bank-conflict counters
```

## 8. Future work

- Compare against CUTLASS/CuTe.
- Sweep non-square and non-multiple-of-32 shapes.
- Try a vectorised `float4` variant and an XOR-swizzled tile, for
  completeness (§5).

## License

MIT, see [LICENSE](LICENSE).

## References

1. M. Harris, "An Efficient Matrix Transpose in CUDA C/C++", NVIDIA Developer
   Blog, 2013.
2. NVIDIA, *CUDA C++ Programming Guide*, §"Shared Memory".
3. NVIDIA, *CUDA C++ Best Practices Guide*, §"Coalesced Access to Global Memory".
