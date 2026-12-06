#include "kernel.h"

int64_t run_kernel(const int32_t *a, int n)
{
    int64_t sum = 0;

    int i = 0;
    for (; i + 3 < n; i += 4) {
        int64_t x0 = a[i];
        int64_t x1 = a[i + 1];
        int64_t x2 = a[i + 2];
        int64_t x3 = a[i + 3];
        sum += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    }

    for (; i < n; i++) {
        int64_t x = a[i];
        sum += x * x;
    }

    return sum;
}
