#include "kernel.h"

double run_kernel(const uint8_t *a, const int32_t *b, int n, int m, weight_fn w)
{
    int64_t total = 0;
    for (int i = 0; i < n; i++) {
        int32_t wi = w(i);
        const uint8_t *row = a + (long)i * m;

        int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int j = 0;
        for (; j + 3 < m; j += 4) {
            s0 += (int64_t)row[j] * wi + b[j];
            s1 += (int64_t)row[j + 1] * wi + b[j + 1];
            s2 += (int64_t)row[j + 2] * wi + b[j + 2];
            s3 += (int64_t)row[j + 3] * wi + b[j + 3];
        }
        for (; j < m; j++)
            s0 += (int64_t)row[j] * wi + b[j];
        total += s0 + s1 + s2 + s3;
    }
    return (double)total;
}