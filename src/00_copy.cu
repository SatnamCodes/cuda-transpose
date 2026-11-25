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

#define CHECK_CUBLAS(call)                                            \
do {                                                                   \
    cublasStatus_t st = call;                                         \
    if (st != CUBLAS_STATUS_SUCCESS) {                                \
        std::cerr << "cuBLAS Error: " << st << " at line " << __LINE__ \
                  << std::endl;                                       \
        exit(EXIT_FAILURE);                                           \
    }                                                                  \
} while(0)

__global__ void mat_transpose(const float* __restrict__ in , float* __restrict__ out , int M, int N ){
    int x = blockIdx.x*32 +threadIdx.x; //column of in
    int y = blockIdx.y*32 +threadIdx.y; //row of in
    if(x<N && y<M) out[(size_t)x*M+y] = in[(size_t)y*N+x];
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

    // 1) correctness
    mat_transpose<<<grid, block>>>(d_in, d_out, M, N);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c)
            if (h_out[(size_t)c * M + r] != h_in[(size_t)r * N + c]) {
                printf("WRONG at (%d,%d)\n", r, c);
                return 1;
            }
    printf("correct\n");

    // 2) timing
    cudaEvent_t t0, t1;
    CHECK_CUDA(cudaEventCreate(&t0));
    CHECK_CUDA(cudaEventCreate(&t1));
    for (int i = 0; i < 10; ++i) mat_transpose<<<grid, block>>>(d_in, d_out, M, N);  // warmup

    const int iters = 100;
    CHECK_CUDA(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i) mat_transpose<<<grid, block>>>(d_in, d_out, M, N);
    CHECK_CUDA(cudaEventRecord(t1));
    CHECK_CUDA(cudaEventSynchronize(t1));

    float ms;
    CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
    ms /= iters;
    printf("%.4f ms   %.1f GB/s\n", ms, 2.0 * bytes / (ms * 1e-3) / 1e9);
        // roofline: plain device-to-device copy
    CHECK_CUDA(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i)
        CHECK_CUDA(cudaMemcpyAsync(d_out, d_in, bytes, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaEventRecord(t1));
    CHECK_CUDA(cudaEventSynchronize(t1));
    CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
    ms /= iters;
    printf("memcpy: %.4f ms   %.1f GB/s\n", ms, 2.0 * bytes / (ms * 1e-3) / 1e9);
    return 0;
}
