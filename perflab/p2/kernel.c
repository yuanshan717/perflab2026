#include "kernel.h"
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>

#define THREADS 4
#define BATCH 32

typedef struct {
    uint32_t key;
    uint32_t nation;
} CustEntry;

static CustEntry *hash_table;
static uint32_t hash_mask;
static atomic_int next_chunk;
static int64_t chunk_size;
static const FactTable *g_fact;

static uint32_t year_map[2560];

static void* worker(void* arg) {
    int64_t rev[25][7] = {0};
    int64_t cnt[25][7] = {0};

    while (1) {
        int64_t start = atomic_fetch_add_explicit(&next_chunk, chunk_size, memory_order_relaxed);
        if (start >= g_fact->n) break;
        int64_t end = start + chunk_size;
        if (end > g_fact->n) end = g_fact->n;

        for (int64_t i = start; i < end; i += BATCH) {
            int64_t bend = i + BATCH;
            if (bend > end) bend = end;

            for (int64_t j = i; j < bend; j++) {
                if (g_fact->quantity[j] < 25) {
                    uint32_t idx = g_fact->cust_key[j] & hash_mask;
                    __builtin_prefetch(&hash_table[idx], 0, 3);
                }
            }

            for (int64_t j = i; j < bend; j++) {
                if (g_fact->quantity[j] < 25) {
                    uint32_t k = g_fact->cust_key[j];
                    uint32_t idx = k & hash_mask;
                    while (hash_table[idx].key != 0xFFFFFFFF) {
                        if (hash_table[idx].key == k) {
                            int y = year_map[g_fact->date[j]];
                            int g = hash_table[idx].nation;
                            rev[g][y] += (int64_t)g_fact->price[j] * (100 - g_fact->discount[j]);
                            cnt[g][y]++;
                            break;
                        }
                        idx = (idx + 1) & hash_mask;
                    }
                }
            }
        }
    }

    int64_t *out_rev = (int64_t*)arg;
    for (int i = 0; i < 25 * 7; i++) {
        atomic_fetch_add((atomic_llong*)&out_rev[i], rev[i / 7][i % 7]);
        atomic_fetch_add((atomic_llong*)&out_rev[175 + i], cnt[i / 7][i % 7]);
    }
    return NULL;
}

void run_query(const FactTable *fact, const CustomerTable *cust,
               int64_t revenue[NATIONS][YEARS], int64_t count[NATIONS][YEARS]) {
    g_fact = fact;

    int days_in_month[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    int cum_days[7] = {0, 366, 731, 1096, 1461, 1827, 2192};
    for (int y = 0; y < 7; y++) {
        int year = 1992 + y;
        int is_leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
        int d = cum_days[y];
        for (int m = 0; m < 12; m++) {
            int len = days_in_month[m] + (m == 1 && is_leap ? 1 : 0);
            for (int day = 0; day < len; day++) {
                year_map[d + day] = y;
            }
            d += len;
        }
    }

    uint32_t cap = 1;
    while (cap < cust->n * 2) cap <<= 1;
    hash_mask = cap - 1;
    hash_table = (CustEntry*)malloc(cap * sizeof(CustEntry));
    for (uint32_t i = 0; i < cap; i++) hash_table[i].key = 0xFFFFFFFF;

    for (int64_t i = 0; i < cust->n; i++) {
        if (cust->segment[i] == 1) {
            uint32_t k = cust->key[i];
            uint32_t idx = k & hash_mask;
            while (hash_table[idx].key != 0xFFFFFFFF) {
                idx = (idx + 1) & hash_mask;
            }
            hash_table[idx].key = k;
            hash_table[idx].nation = cust->nation[i];
        }
    }

    chunk_size = fact->n / (THREADS * 8);
    if (chunk_size < 1024) chunk_size = 1024;
    atomic_store(&next_chunk, 0);

    int64_t *combined = (int64_t*)calloc(350, sizeof(int64_t));
    pthread_t threads[THREADS];
    for (int i = 0; i < THREADS; i++) {
        pthread_create(&threads[i], NULL, worker, combined);
    }
    for (int i = 0; i < THREADS; i++) pthread_join(threads[i], NULL);

    memcpy(revenue, combined, 175 * sizeof(int64_t));
    memcpy(count, combined + 175, 175 * sizeof(int64_t));

    free(combined);
    free(hash_table);
}