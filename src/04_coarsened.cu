// 04: padded tile, 32x8 threads, each thread moves 4 elements (rows ty, ty+8,
// ty+16, ty+24). Same traffic and conflict-free tile as 02, but a quarter of
// the threads, so each one has 4 independent loads in flight and the
// per-element index/bounds overhead is amortised.
#include "common.cuh"

constexpr int TILE = 32, ROWS = 8;

__global__ void transpose_coarsened(const float* __restrict__ in, float* __restrict__ out, int M, int N) {
    __shared__ float tile[TILE][TILE + 1];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
#pragma unroll
    for (int j = 0; j < TILE; j += ROWS)
        if (x < N && y + j < M) tile[threadIdx.y + j][threadIdx.x] = in[(size_t)(y + j) * N + x];

    __syncthreads();

    int ox = blockIdx.y * TILE + threadIdx.x;
    int oy = blockIdx.x * TILE + threadIdx.y;
#pragma unroll
    for (int j = 0; j < TILE; j += ROWS)
        if (ox < M && oy + j < N) out[(size_t)(oy + j) * M + ox] = tile[threadIdx.x][threadIdx.y + j];
}

int main(int argc, char** argv) {
    Problem p = make_problem(argc, argv);
    dim3 block(TILE, ROWS), grid((p.N + TILE - 1) / TILE, (p.M + TILE - 1) / TILE);

    run_memcpy(p);
    run("coarsened", true, [&] { transpose_coarsened<<<grid, block>>>(p.d_in, p.d_out, p.M, p.N); }, p);
    return 0;
}
