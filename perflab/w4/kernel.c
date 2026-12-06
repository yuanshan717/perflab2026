#include "kernel.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>

#define NUM_THREADS 4
#define CHUNK_SIZE 256

static atomic_long next_task = 0;
static long total_n = 0;
static const uint32_t *global_a = NULL;

typedef struct {
    uint64_t sum;
    char padding[64 - sizeof(uint64_t)]; 
} thread_result_t;

static thread_result_t results[NUM_THREADS];

void* worker(void* arg) {
    int tid = *(int*)arg;
    uint64_t local_sum = 0;
    
    while (1) {
        long start = atomic_fetch_add_explicit(&next_task, CHUNK_SIZE, memory_order_relaxed);
        if (start >= total_n) {
            break; 
        }
        
        long end = start + CHUNK_SIZE;
        if (end > total_n) end = total_n;

        for (long i = start; i < end; i++) {
            local_sum += elem(global_a[i]);
        }
    }
    
    results[tid].sum = local_sum;
    return NULL;
}

uint64_t run_kernel(const uint32_t *a, long n) {
    global_a = a;
    total_n = n;
    atomic_store_explicit(&next_task, 0, memory_order_relaxed);
    
    pthread_t threads[NUM_THREADS];
    int tids[NUM_THREADS];

    for (int i = 0; i < NUM_THREADS; i++) {
        tids[i] = i;
        results[i].sum = 0;
        pthread_create(&threads[i], NULL, worker, &tids[i]);
    }

    for (int i = 0; i < NUM_THREADS; i++) {
        pthread_join(threads[i], NULL);
    }

    uint64_t total = 0;
    for (int i = 0; i < NUM_THREADS; i++) {
        total += results[i].sum;
    }
    
    return total;
}