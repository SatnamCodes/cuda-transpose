// 03: cuBLAS reference. cublasSgeam computes C = alpha*op(A) + beta*op(B);
// with alpha = 1, beta = 0, op(A) = A^T it is an out-of-place transpose.
// cuBLAS is column-major: our row-major M x N input is a column-major N x M
// matrix (ld = N), and the row-major N x M output is column-major M x N (ld = M).
#include <cublas_v2.h>
#include "common.cuh"

#define CUBLAS_CHECK(call)                                                      \
    do {                                                                        \
        cublasStatus_t st_ = (call);                                            \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                     \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", st_, __FILE__, __LINE__); \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

int main(int argc, char** argv) {
    Problem p = make_problem(argc, argv);
    cublasHandle_t h;
    CUBLAS_CHECK(cublasCreate(&h));
    const float one = 1.f, zero = 0.f;

    run_memcpy(p);
    run("cublas", true, [&] {
        // B is unused (beta = 0); cuBLAS allows B == C when op(B) = N and ldb == ldc.
        CUBLAS_CHECK(cublasSgeam(h, CUBLAS_OP_T, CUBLAS_OP_N, p.M, p.N,
                                 &one, p.d_in, p.N, &zero, p.d_out, p.M, p.d_out, p.M));
    }, p);

    CUBLAS_CHECK(cublasDestroy(h));
    return 0;
}
