#include "kernel.h"
#include <string.h>

#define BS 64

void run_kernel(const int32_t *A, const int32_t *B, int64_t *C, int n)
{
    memset(C, 0, (size_t)n * n * sizeof(int64_t));

    for (int ii = 0; ii < n; ii += BS) {
        for (int kk = 0; kk < n; kk += BS) {
            for (int jj = 0; jj < n; jj += BS) {
                int i_end = (ii + BS < n) ? ii + BS : n;
                int k_end = (kk + BS < n) ? kk + BS : n;
                int j_end = (jj + BS < n) ? jj + BS : n;
                for (int i = ii; i < i_end; i++) {
                    for (int k = kk; k < k_end; k++) {
                        int32_t a_ik = A[i * n + k];
                        for (int j = jj; j < j_end; j++) {
                            C[i * n + j] += (int64_t)a_ik * B[k * n + j];
                        }
                    }
                }
            }
        }
    }
}