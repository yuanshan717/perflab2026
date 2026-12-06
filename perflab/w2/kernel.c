#include "kernel.h"
#include <immintrin.h>

long run_kernel(const int32_t *a, long n, int32_t *out)
{
    long k = 0;
    long i = 0;

    for (; i + 15 < n; i += 16) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __mmask16 mask = _mm512_cmpgt_epi32_mask(va, _mm512_setzero_si512());
        int count = __builtin_popcount(mask);

        _mm512_mask_compressstoreu_epi32(out + k, mask, va);
        k += count;
    }

    for (; i < n; i++) {
        out[k] = a[i];
        k += (a[i] > 0);
    }

    return k;
}