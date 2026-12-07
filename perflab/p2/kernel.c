#include "kernel.h"
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>

#define THREADS 4
#define BATCH 64

typedef struct {
    int tid;
    const FactTable *fact;
    uint32_t *keys;
    uint8_t  *nations;
    uint32_t  mask;
    int64_t   rev[25][7];
    int64_t   cnt[25][7];
} WorkerArg;

static uint32_t year_map[2560];
static atomic_int next_chunk;
static int64_t chunk_size;
static int64_t g_n;

static void* worker(void* p) {
    WorkerArg *a = (WorkerArg*)p;
    const FactTable *fact = a->fact;
    uint32_t *keys = a->keys;
    uint8_t  *nations = a->nations;
    uint32_t mask = a->mask;
    int64_t *rev = &a->rev[0][0];
    int64_t *cnt = &a->cnt[0][0];

    uint32_t bkeys[BATCH];
    int32_t  bpos[BATCH];
    int      bcnt;

    while (1) {
        int64_t start = atomic_fetch_add_explicit(&next_chunk, chunk_size, memory_order_relaxed);
        if (start >= g_n) break;
        int64_t end = start + chunk_size;
        if (end > g_n) end = g_n;

        for (int64_t i = start; i < end; i += BATCH) {
            int64_t bend = i + BATCH;
            if (bend > end) bend = end;

            bcnt = 0;
            for (int64_t j = i; j < bend; j++) {
                if (fact->quantity[j] < 25) {
                    uint32_t k = fact->cust_key[j];
                    uint32_t idx = k & mask;
                    __builtin_prefetch(&keys[idx], 0, 3);
                    bkeys[bcnt] = k;
                    bpos[bcnt] = (int32_t)(j - i);
                    bcnt++;
                }
            }

            for (int t = 0; t < bcnt; t++) {
                uint32_t k = bkeys[t];
                uint32_t idx = k & mask;
                while (1) {
                    uint32_t hk = keys[idx];
                    if (hk == k) {
                        int64_t j = i + bpos[t];
                        int y = year_map[fact->date[j]];
                        int g = nations[idx];
                        rev[g * 7 + y] += (int64_t)fact->price[j] * (100 - fact->discount[j]);
                        cnt[g * 7 + y]++;
                        break;
                    }
                    if (hk == 0xFFFFFFFFu) break;
                    idx = (idx + 1) & mask;
                }
            }
        }
    }
    return NULL;
}

void run_query(const FactTable *fact, const CustomerTable *cust,
               int64_t revenue[NATIONS][YEARS], int64_t count[NATIONS][YEARS]) {
    g_n = fact->n;

    {
        static int inited = 0;
        if (!inited) {
            int dim[12] = {31,28,31,30,31,30,31,31,30,31,30,31};
            int cum[7] = {0,366,731,1096,1461,1827,2192};
            for (int y = 0; y < 7; y++) {
                int yr = 1992 + y;
                int leap = (yr%4==0 && yr%100!=0) || (yr%400==0);
                int d = cum[y];
                for (int m = 0; m < 12; m++) {
                    int len = dim[m] + (m==1 && leap ? 1 : 0);
                    for (int day = 0; day < len; day++) year_map[d+day] = y;
                    d += len;
                }
            }
            inited = 1;
        }
    }

    int64_t m = 0;
    for (int64_t i = 0; i < cust->n; i++)
        if (cust->segment[i] == 1) m++;

    uint32_t cap = 16;
    while ((int64_t)cap < m * 4 / 3 + 1) cap <<= 1;
    uint32_t mask = cap - 1;

    uint32_t *keys = (uint32_t*)malloc((size_t)cap * 4);
    uint8_t  *nations = (uint8_t*)malloc((size_t)cap);
    memset(keys, 0xFF, (size_t)cap * 4);

    for (int64_t i = 0; i < cust->n; i++) {
        if (cust->segment[i] == 1) {
            uint32_t k = cust->key[i];
            uint32_t idx = k & mask;
            while (keys[idx] != 0xFFFFFFFFu) idx = (idx + 1) & mask;
            keys[idx] = k;
            nations[idx] = cust->nation[i];
        }
    }

    chunk_size = fact->n / (THREADS * 16);
    if (chunk_size < 2048) chunk_size = 2048;
    atomic_store(&next_chunk, 0);

    WorkerArg args[THREADS];
    pthread_t th[THREADS];
    for (int t = 0; t < THREADS; t++) {
        args[t].tid = t;
        args[t].fact = fact;
        args[t].keys = keys;
        args[t].nations = nations;
        args[t].mask = mask;
        memset(args[t].rev, 0, sizeof(args[t].rev));
        memset(args[t].cnt, 0, sizeof(args[t].cnt));
        pthread_create(&th[t], NULL, worker, &args[t]);
    }
    for (int t = 0; t < THREADS; t++) pthread_join(th[t], NULL);

    for (int g = 0; g < 25; g++)
        for (int y = 0; y < 7; y++) {
            int64_t r = 0, c = 0;
            for (int t = 0; t < THREADS; t++) {
                r += args[t].rev[g][y];
                c += args[t].cnt[g][y];
            }
            revenue[g][y] = r;
            count[g][y] = c;
        }

    free(keys);
    free(nations);
}