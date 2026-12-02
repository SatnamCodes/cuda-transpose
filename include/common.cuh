#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error: %s\n  at %s:%d\n  in: %s\n",      \
                    cudaGetErrorString(err_), __FILE__, __LINE__, #call);  \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)

constexpr int WARMUP = 10;
constexpr int ITERS  = 100;

// Problem setup shared by every benchmark: an M x N row-major float matrix.
struct Problem {
    int M, N;
    size_t n, bytes;
    std::vector<float> h_in, h_out;
    float *d_in = nullptr, *d_out = nullptr;

    Problem(int M_, int N_) : M(M_), N(N_), n((size_t)M_ * N_), bytes(n * sizeof(float)),
                              h_in(n), h_out(n) {
        for (size_t i = 0; i < n; ++i) h_in[i] = (float)(i % 100003);
        CUDA_CHECK(cudaMalloc(&d_in, bytes));
        CUDA_CHECK(cudaMalloc(&d_out, bytes));
        CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
    }
    Problem(const Problem&) = delete;
    ~Problem() {
        cudaFree(d_in);
        cudaFree(d_out);
    }

    // out (N x M) must equal in (M x N) transposed.
    bool verify(const char* name) {
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < N; ++c)
                if (h_out[(size_t)c * M + r] != h_in[(size_t)r * N + c]) {
                    printf("%-10s WRONG at in(%d,%d)\n", name, r, c);
                    return false;
                }
        return true;
    }
};

// Matrix size from argv: `prog [M [N]]`, default 4096 x 4096.
inline Problem make_problem(int argc, char** argv) {
    int M = argc > 1 ? atoi(argv[1]) : 4096;
    int N = argc > 2 ? atoi(argv[2]) : M;
    return Problem(M, N);
}

// Times `launch` with CUDA events: WARMUP untimed runs, then the median of
// ITERS individually timed runs. If `check`, verifies the output first.
// Prints one line:  <name> <ms> ms <GB/s> GB/s [correct]
template <class F>
void run(const char* name, bool check, F&& launch, Problem& p) {
    if (check) {
        CUDA_CHECK(cudaMemset(p.d_out, 0xFF, p.bytes));
        launch();
        CUDA_CHECK(cudaGetLastError());
        if (!p.verify(name)) return;
    }
    for (int i = 0; i < WARMUP; ++i) launch();
    CUDA_CHECK(cudaGetLastError());

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    std::vector<float> times(ITERS);
    for (int i = 0; i < ITERS; ++i) {
        CUDA_CHECK(cudaEventRecord(t0));
        launch();
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        CUDA_CHECK(cudaEventElapsedTime(&times[i], t0, t1));
    }
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));

    std::sort(times.begin(), times.end());
    float ms = times[ITERS / 2];
    // Effective bandwidth: every element is read once and written once.
    double gbs = 2.0 * p.bytes / (ms * 1e-3) / 1e9;
    printf("%-10s %8.4f ms  %7.1f GB/s  %s\n", name, ms, gbs, check ? "correct" : "");
}

inline void run_memcpy(Problem& p) {
    run("memcpy", false, [&] {
        CUDA_CHECK(cudaMemcpyAsync(p.d_out, p.d_in, p.bytes, cudaMemcpyDeviceToDevice));
    }, p);
}
