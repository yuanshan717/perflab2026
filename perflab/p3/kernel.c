#include "kernel.h"
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>

static uint8_t *g_W_u8;
static const int8_t *g_X;
static const int32_t *g_mult;
static const uint8_t *g_expert;
static const uint8_t *g_gate;
static int8_t *g_Y;
static int g_T, g_N, g_K, g_shift;

typedef struct {
    uint16_t idx[2];
} TaskInfo;

static TaskInfo *g_tasks[8];
static int g_task_cnt[8];
static atomic_int g_next_e;

static inline int32_t hsum_epi32(__m512i v) {
    __m256i lo = _mm512_castsi512_si256(v);
    __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    __m256i sum = _mm256_add_epi32(lo, hi);
    __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2)));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum128);
}

static void* worker(void* arg) {
    while (1) {
        int e = atomic_fetch_add_explicit(&g_next_e, 1, memory_order_relaxed);
        if (e >= 8) break;
        
        int t_cnt = g_task_cnt[e];
        if (t_cnt == 0) continue;
        
        const uint8_t *w_base = g_W_u8 + (size_t)e * g_N * g_K;
        const int32_t *m_base = g_mult + (size_t)e * g_N;
        
        for (int n = 0; n < g_N; n += 4) {
            const uint8_t *w_ptr = w_base + (size_t)n * g_K;
            __m512i acc0 = _mm512_setzero_si512();
            __m512i acc1 = _mm512_setzero_si512();
            __m512i acc2 = _mm512_setzero_si512();
            __m512i acc3 = _mm512_setzero_si512();
            
            for (int k = 0; k < g_K; k += 64) {
                __m512i w0 = _mm512_loadu_si512(w_ptr + 0 * g_K + k);
                __m512i w1 = _mm512_loadu_si512(w_ptr + 1 * g_K + k);
                __m512i w2 = _mm512_loadu_si512(w_ptr + 2 * g_K + k);
                __m512i w3 = _mm512_loadu_si512(w_ptr + 3 * g_K + k);
                
                for (int t_i = 0; t_i < t_cnt; t_i++) {
                    uint16_t t_gate = g_tasks[e][t_i].idx[0];
                    uint16_t t_i_idx = g_tasks[e][t_i].idx[1];
                    int t = t_i_idx >> 1;
                    int i_idx = t_i_idx & 1;
                    
                    __m512i x_vec = _mm512_loadu_si512(g_X + (size_t)t * g_K + k);
                    __m512i x_signed = _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(x_vec, 0));
                    
                    __m512i x_sum = _mm512_setzero_si512();
                    __m512i x_lo = _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(x_vec, 0));
                    __m512i x_hi = _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(x_vec, 1));
                    x_sum = _mm512_add_epi32(x_sum, x_lo);
                    x_sum = _mm512_add_epi32(x_sum, x_hi);
                    
                    int32_t xs = hsum_epi32(x_sum) * 128;
                    
                    acc0 = _mm512_dpbusd_epi32(acc0, w0, x_vec);
                    acc1 = _mm512_dpbusd_epi32(acc1, w1, x_vec);
                    acc2 = _mm512_dpbusd_epi32(acc2, w2, x_vec);
                    acc3 = _mm512_dpbusd_epi32(acc3, w3, x_vec);
                    
                    int32_t a0 = hsum_epi32(acc0) - xs;
                    int32_t a1 = hsum_epi32(acc1) - xs;
                    int32_t a2 = hsum_epi32(acc2) - xs;
                    int32_t a3 = hsum_epi32(acc3) - xs;
                    
                    int64_t v0 = ((int64_t)a0 * m_base[n + 0] + (1LL << (g_shift - 1))) >> g_shift;
                    int64_t v1 = ((int64_t)a1 * m_base[n + 1] + (1LL << (g_shift - 1))) >> g_shift;
                    int64_t v2 = ((int64_t)a2 * m_base[n + 2] + (1LL << (g_shift - 1))) >> g_shift;
                    int64_t v3 = ((int64_t)a3 * m_base[n + 3] + (1LL << (g_shift - 1))) >> g_shift;
                    
                    int g = (int)t_gate;
                    int64_t s0 = g * v0;
                    int64_t s1 = g * v1;
                    int64_t s2 = g * v2;
                    int64_t s3 = g * v3;
                    
                    int32_t *y_ptr = (int32_t*)&g_Y[(size_t)t * g_N + n];
                    if (i_idx == 0) {
                        y_ptr[0] = (int32_t)s0;
                        y_ptr[1] = (int32_t)s1;
                        y_ptr[2] = (int32_t)s2;
                        y_ptr[3] = (int32_t)s3;
                    } else {
                        y_ptr[0] += (int32_t)s0;
                        y_ptr[1] += (int32_t)s1;
                        y_ptr[2] += (int32_t)s2;
                        y_ptr[3] += (int32_t)s3;
                    }
                }
            }
        }
    }
    return NULL;
}

void run_kernel(int T, int N, int K, const int8_t *X, const int8_t *W, const int32_t *mult, int shift,
                const uint8_t *expert, const uint8_t *gate, int8_t *Y)
{
    g_T = T; g_N = N; g_K = K; g_shift = shift;
    g_X = X; g_mult = mult; g_expert = expert; g_gate = gate; g_Y = Y;

    g_W_u8 = (uint8_t*)_mm_malloc((size_t)8 * N * K, 64);
    for (size_t i = 0; i < (size_t)8 * N * K; i++) g_W_u8[i] = (uint8_t)((int)W[i] + 128);

    static _Atomic int task_offsets[9] = {0};
    for (int t = 0; t < T; t++) {
        atomic_fetch_add_explicit(&task_offsets[expert[2*t] + 1], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&task_offsets[expert[2*t+1] + 1], 1, memory_order_relaxed);
    }
    for (int e = 0; e < 8; e++) {
        g_task_cnt[e] = task_offsets[e+1];
    }
    for (int e = 0; e < 8; e++) {
        g_tasks[e] = (TaskInfo*)malloc(g_task_cnt[e] * sizeof(TaskInfo));
        task_offsets[e+1] = 0;
    }

    for (int t = 0; t < T; t++) {
        int e0 = expert[2*t], e1 = expert[2*t+1];
        int p0 = atomic_fetch_add_explicit(&task_offsets[e0 + 1], 1, memory_order_relaxed);
        g_tasks[e0][p0].idx[0] = gate[2*t];
        g_tasks[e0][p0].idx[1] = (uint16_t)(t << 1 | 0);
        int p1 = atomic_fetch_add_explicit(&task_offsets[e1 + 1], 1, memory_order_relaxed);
        g_tasks[e1][p1].idx[0] = gate[2*t+1];
        g_tasks[e1][p1].idx[1] = (uint16_t)(t << 1 | 1);
    }

    int32_t *Y_tmp = (int32_t*)_mm_malloc((size_t)T * N * sizeof(int32_t), 64);
    memset(Y_tmp, 0, (size_t)T * N * sizeof(int32_t));
    g_Y = (int8_t*)Y_tmp;

    atomic_store(&g_next_e, 0);
    pthread_t threads[4];
    for (int i = 0; i < 4; i++) pthread_create(&threads[i], NULL, worker, NULL);
    for (int i = 0; i < 4; i++) pthread_join(threads[i], NULL);

    for (int t = 0; t < T; t++) {
        for (int n = 0; n < N; n++) {
            int64_t s = ((int64_t)Y_tmp[(size_t)t * g_N + n] + 128) >> 8;
            g_Y[(size_t)t * g_N + n] = (int8_t)(s < -128 ? -128 : s > 127 ? 127 : s);
        }
    }

    _mm_free(Y_tmp);
    _mm_free(g_W_u8);
    for (int e = 0; e < 8; e++) free(g_tasks[e]);
}