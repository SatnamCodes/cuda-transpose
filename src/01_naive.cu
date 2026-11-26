#include <iostream>
#include<cuda.h>
#include<cudaProfiler.h>
#include<cuda_runtime.h>
#include<cublas_v2.h>
#include<vector>
#include<cstring>
#include <cstdlib>
#include <algorithm>
#include <cstdint>
#include <cstdio>
using namespace std;
__global__ void transpose_tiled(const float* __restrict__ in , float* __restrict__ out , int M , int N){
    __shared__ float tile[32][32];

    int x = blockIdx.x * 32 +threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    if(x<N && y<M) tile[threadIdx.y][threadIdx.x] = in[(size_t)y*N+x];

    __syncthreads();

    int ox = blockIdx.y*32+threadIdx.x;
    int oy = blockIdx.x * 32 + threadIdx.y;

    if(ox<M && oy<N) out[(size_t)oy*M+ox]=tile[threadIdx.x][threadIdx.y];
}

#define CHECK_CUDA(call)                                      \
do {                                                           \
    cudaError_t err = call;                                   \
    if(err != cudaSuccess){                                   \
        std::cerr << "CUDA Error: "                           \
                  << cudaGetErrorString(err)                  \
                  << " at line " << __LINE__ << std::endl;    \
        exit(EXIT_FAILURE);                                   \
    }                                                          \
} while(0)

template <class F>
void run(const char* name , bool check , F&& launch , const vector<float> &h_in , vector<float>& h_out ,float* d_out , int M , int N, size_t bytes){
    if(check){
        CHECK_CUDA(cudaMemset(d_out,0xFF,bytes));
        launch();
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, bytes,cudaMemcpyDeviceToHost));
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < N; ++c)
                if (h_out[(size_t)c * M + r] != h_in[(size_t)r * N + c]) {
                    printf("%-10s WRONG at in(%d,%d)\n", name, r, c);
                    return;
                }
    }
    
    for (int i = 0; i < 10; ++i) launch();                    // warmup
    cudaEvent_t t0, t1;
    CHECK_CUDA(cudaEventCreate(&t0));
    CHECK_CUDA(cudaEventCreate(&t1));
    const int iters = 100;
    CHECK_CUDA(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i) launch();
    CHECK_CUDA(cudaEventRecord(t1));
    CHECK_CUDA(cudaEventSynchronize(t1));
    float ms;
    CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
    ms /= iters;
    printf("%-10s %8.4f ms  %7.1f GB/s  %s\n", name, ms, 2.0 * bytes / (ms * 1e-3) / 1e9,
           check ? "correct" : "");
}

int main() {
    const int M = 4096, N = 4096;
    const size_t n = (size_t)M * N, bytes = n * sizeof(float);

    std::vector<float> h_in(n), h_out(n);
    for (size_t i = 0; i < n; ++i) h_in[i] = (float)(i % 100003);

    float *d_in, *d_out;
    CHECK_CUDA(cudaMalloc(&d_in, bytes));
    CHECK_CUDA(cudaMalloc(&d_out, bytes));
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    dim3 block(32, 32), grid((N + 31) / 32, (M + 31) / 32);

    run("memcpy", false, [&] { CHECK_CUDA(cudaMemcpyAsync(d_out, d_in, bytes, cudaMemcpyDeviceToDevice)); },
        h_in, h_out, d_out, M, N, bytes);
    run("naive", true, [&] { transpose_tiled<<<grid, block>>>(d_in, d_out, M, N); },
        h_in, h_out, d_out, M, N, bytes);

    run("tiled", true, [&] { transpose_tiled<<<grid, block>>>(d_in, d_out, M, N); },
    h_in, h_out, d_out, M, N, bytes);

    return 0;
}