// 00: naive transpose. Reads are coalesced; writes are strided by M floats,
// so each warp's store touches 32 different cache lines.
#include "common.cuh"

__global__ void transpose_naive(const float* __restrict__ in, float* __restrict__ out, int M, int N) {
    int x = blockIdx.x * 32 + threadIdx.x;  // column of in
    int y = blockIdx.y * 32 + threadIdx.y;  // row of in
    if (x < N && y < M) out[(size_t)x * M + y] = in[(size_t)y * N + x];
}

int main(int argc, char** argv) {
    Problem p = make_problem(argc, argv);
    dim3 block(32, 32), grid((p.N + 31) / 32, (p.M + 31) / 32);

    run_memcpy(p);
    run("naive", true, [&] { transpose_naive<<<grid, block>>>(p.d_in, p.d_out, p.M, p.N); }, p);
    return 0;
}
