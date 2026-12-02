// 02: tiled transpose with one column of padding. Row stride 33 maps
// tile[tx][ty] to bank (tx + ty) % 32, so the column read is conflict-free.
#include "common.cuh"

__global__ void transpose_padded(const float* __restrict__ in, float* __restrict__ out, int M, int N) {
    __shared__ float tile[32][33];

    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    if (x < N && y < M) tile[threadIdx.y][threadIdx.x] = in[(size_t)y * N + x];

    __syncthreads();

    int ox = blockIdx.y * 32 + threadIdx.x;
    int oy = blockIdx.x * 32 + threadIdx.y;
    if (ox < M && oy < N) out[(size_t)oy * M + ox] = tile[threadIdx.x][threadIdx.y];
}

int main(int argc, char** argv) {
    Problem p = make_problem(argc, argv);
    dim3 block(32, 32), grid((p.N + 31) / 32, (p.M + 31) / 32);

    run_memcpy(p);
    run("padded", true, [&] { transpose_padded<<<grid, block>>>(p.d_in, p.d_out, p.M, p.N); }, p);
    return 0;
}
