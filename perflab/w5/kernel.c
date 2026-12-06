#include "kernel.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#define NUM_THREADS 4

typedef struct {
    uint32_t A;
    uint32_t B;
} SegmentFunc;

static SegmentFunc *segments = NULL;
static long num_segments = 0;
static const uint8_t *g_c = NULL;
static const uint32_t *g_ta = NULL;
static const uint32_t *g_tb = NULL;

static atomic_long next_segment = 0;


void* worker(void* arg) {
    (void)arg;
    while (1) {
        long start_seg = atomic_fetch_add_explicit(&next_segment, 4, memory_order_relaxed);
        if (start_seg >= num_segments) break;
        
        long end_seg = start_seg + 4;
        if (end_seg > num_segments) end_seg = num_segments;
        
        int count = end_seg - start_seg;

        uint32_t A[4] = {1, 1, 1, 1};
        uint32_t B[4] = {0, 0, 0, 0};

        for (int j = 0; j < STRIDE; j++) {
            for (int k = 0; k < count; k++) {
                long seg_idx = start_seg + k;
                long idx = seg_idx * STRIDE + j;

                if (idx >= n) continue; 
                
                uint8_t ci = g_c[idx];
                uint32_t ta_val = g_ta[ci];
                uint32_t tb_val = g_tb[ci];
                
                A[k] = ta_val * A[k];
                B[k] = ta_val * B[k] + tb_val;
            }
        }

        for (int k = 0; k < count; k++) {
            segments[start_seg + k].A = A[k];
            segments[start_seg + k].B = B[k];
        }
    }
    return NULL;
}

uint32_t run_kernel(const uint8_t *c, long n, const uint32_t ta[256], const uint32_t tb[256],
                    uint32_t y0, uint32_t *out) {
    g_c = c;
    g_ta = ta;
    g_tb = tb;

    num_segments = n / STRIDE;

    if (num_segments > 0) {
        segments = (SegmentFunc*)malloc(num_segments * sizeof(SegmentFunc));
        atomic_store_explicit(&next_segment, 0, memory_order_relaxed);
        
        pthread_t threads[NUM_THREADS];
        for (int i = 0; i < NUM_THREADS; i++) {
            pthread_create(&threads[i], NULL, worker, NULL);
        }
        for (int i = 0; i < NUM_THREADS; i++) {
            pthread_join(threads[i], NULL);
        }
    }

    uint32_t y = y0;
    for (long k = 0; k < num_segments; k++) {
        y = segments[k].A * y + segments[k].B;
        out[k] = y; 
    }
    
    long processed = num_segments * STRIDE;
    for (long i = processed; i < n; i++) {
        y = ta[c[i]] * y + tb[c[i]];
    }
    
    if (segments) free(segments);
    return y;
}