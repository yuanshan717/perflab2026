#include "kernel.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>

#define THREADS 4
#define ROW_BLOCK 32

static int W, H, PW, PH, TW, TH;
static const uint8_t *g_img;
static uint32_t *g_hist;
static uint32_t *g_tiles;

static atomic_int next_row;
static const int G[5] = {1, 4, 6, 4, 1};

static uint16_t sqrt_tab[256 * 256];

static void* worker(void* arg) {
    int tid = *(int*)arg;
    uint32_t *my_hist = (uint32_t*)calloc(256, sizeof(uint32_t));
    uint32_t *my_tiles = (uint32_t*)calloc(TW * TH, sizeof(uint32_t));

    uint8_t *pad_img = (uint8_t*)malloc(PW * PH);
    for (int y = 0; y < PH; y++) {
        int sy = y - 2;
        if (sy < 0) sy = 0; else if (sy >= H) sy = H - 1;
        for (int x = 0; x < PW; x++) {
            int sx = x - 2;
            if (sx < 0) sx = 0; else if (sx >= W) sx = W - 1;
            pad_img[y * PW + x] = g_img[sy * W + sx];
        }
    }

    uint16_t *blur = (uint16_t*)malloc(PW * PH * sizeof(uint16_t));
    for (int y = 0; y < PH; y++) {
        uint8_t *row = pad_img + y * PW;
        for (int x = 0; x < PW; x++) {
            int sum = G[0]*row[x] + G[1]*row[x > 1 ? x-1 : 0] + G[2]*row[x] + G[3]*row[x < PW-2 ? x+1 : PW-1] + G[4]*row[x < PW-3 ? x+2 : PW-1];
            blur[y * PW + x] = (sum + 128) >> 8;
        }
    }

    int *s_rows = (int*)calloc(PW * 3, sizeof(int));
    int16_t *gx_rows = (int16_t*)malloc(PW * 3 * sizeof(int16_t));
    int16_t *gy_rows = (int16_t*)malloc(PW * 3 * sizeof(int16_t));

    while (1) {
        int start_y = atomic_fetch_add_explicit(&next_row, ROW_BLOCK, memory_order_relaxed);
        if (start_y >= H) break;
        int end_y = start_y + ROW_BLOCK;
        if (end_y > H) end_y = H;

        int curr_row_idx = start_y % 3;

        for (int y = start_y; y < end_y; y++) {
            int py = y + 2;
            int *s_cur = s_rows + curr_row_idx * PW;
            int *s_up = s_rows + ((curr_row_idx + 2) % 3) * PW;
            int *s_dn = s_rows + ((curr_row_idx + 1) % 3) * PW;
            int16_t *gx_cur = gx_rows + curr_row_idx * PW;
            int16_t *gy_cur = gy_rows + curr_row_idx * PW;

            for (int x = 0; x < PW; x++) {
                int gx = (blur[(py-1)*PW + x+2] + 2*blur[py*PW + x+2] + blur[(py+1)*PW + x+2])
                       - (blur[(py-1)*PW + x]   + 2*blur[py*PW + x]   + blur[(py+1)*PW + x]);
                int gy = (blur[(py+1)*PW + x]   + 2*blur[(py+1)*PW + x+1] + blur[(py+1)*PW + x+2])
                       - (blur[(py-1)*PW + x]   + 2*blur[(py-1)*PW + x+1] + blur[(py-1)*PW + x+2]);
                gx_cur[x] = gx;
                gy_cur[x] = gy;
                int s = gx * gx + gy * gy;
                s_cur[x] = s;
                int m = s < 65025 ? sqrt_tab[s] : 255;
                my_hist[m]++;
            }

            for (int x = 0; x < PW; x++) {
                int v = s_cur[x];
                if (v < EDGE_T * EDGE_T) continue;
                int gx = gx_cur[x], gy = gy_cur[x];
                int ax = abs(gx), ay = abs(gy);
                int a, b;
                if (12 * ay <= 5 * ax) {
                    a = s_cur[x-1];
                    b = s_cur[x+1];
                } else if (12 * ax <= 5 * ay) {
                    a = s_up[x];
                    b = s_dn[x];
                } else if ((gx > 0) == (gy > 0)) {
                    a = s_up[x-1];
                    b = s_dn[x+1];
                } else {
                    a = s_up[x+1];
                    b = s_dn[x-1];
                }
                if (v > a && v >= b) {
                    int tx = x / TILE, ty = y / TILE;
                    if (tx < TW && ty < TH) my_tiles[ty * TW + tx]++;
                }
            }

            curr_row_idx = (curr_row_idx + 1) % 3;
        }
    }

    for (int i = 0; i < 256; i++) atomic_fetch_add((atomic_uint*)&g_hist[i], my_hist[i]);
    for (int i = 0; i < TW * TH; i++) atomic_fetch_add((atomic_uint*)&g_tiles[i], my_tiles[i]);

    free(pad_img); free(blur); free(s_rows); free(gx_rows); free(gy_rows);
    free(my_hist); free(my_tiles);
    return NULL;
}

void run_kernel(const uint8_t *img, int w, int h, uint32_t hist[256], uint32_t *tiles) {
    W = w; H = h; PW = W + 4; PH = H + 4;
    TW = (W + TILE - 1) / TILE; TH = (H + TILE - 1) / TILE;
    g_img = img; g_hist = hist; g_tiles = tiles;

    for (int i = 0; i < 256 * 256; i++) sqrt_tab[i] = (uint16_t)sqrtf((float)i);
    memset(hist, 0, 256 * sizeof(uint32_t));
    memset(tiles, 0, TW * TH * sizeof(uint32_t));

    atomic_store(&next_row, 0);
    pthread_t threads[THREADS];
    int tids[THREADS];
    for (int i = 0; i < THREADS; i++) {
        tids[i] = i;
        pthread_create(&threads[i], NULL, worker, &tids[i]);
    }
    for (int i = 0; i < THREADS; i++) pthread_join(threads[i], NULL);
}