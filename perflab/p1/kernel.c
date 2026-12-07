#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include "kernel.h"

#define TILE 32
#define EDGE_T 64
#define NTHREADS 4
#define ROWS_PER_TASK 64

typedef struct {
    uint8_t *pad;
    int W, H;
    int Wpad, Hpad;
    int TW, TH;
    uint32_t *hist;
    uint32_t *tiles;
    int next_task;
    int tid_counter;
    pthread_mutex_t lock;
} Ctx;

static void *worker(void *arg) {
    Ctx *c = (Ctx *)arg;
    const int W = c->W, H = c->H, Wpad = c->Wpad;
    const int TW = c->TW, TH = c->TH;
    const uint8_t *pad = c->pad;

    pthread_mutex_lock(&c->lock);
    int tid = c->tid_counter++;
    pthread_mutex_unlock(&c->lock);

    uint32_t *lhist = c->hist + (size_t)tid * 256;
    uint32_t *ltiles = c->tiles + (size_t)tid * TW * TH;
    memset(lhist, 0, 256 * sizeof(uint32_t));
    memset(ltiles, 0, (size_t)TW * TH * sizeof(uint32_t));

    uint16_t *tmp_row = malloc(5 * W * sizeof(uint16_t));
    uint8_t *b_buf = malloc(3 * Wpad);
    int32_t *s_buf = malloc(3 * W * sizeof(int32_t));
    int16_t *gx_buf = malloc(3 * W * sizeof(int16_t));
    int16_t *gy_buf = malloc(3 * W * sizeof(int16_t));
    uint8_t **blur_rows = malloc((ROWS_PER_TASK + 2) * sizeof(uint8_t *));
    for (int i = 0; i < ROWS_PER_TASK + 2; i++) blur_rows[i] = malloc(W);

    if (!tmp_row || !b_buf || !s_buf || !gx_buf || !gy_buf || !blur_rows) abort();

    for (;;) {
        pthread_mutex_lock(&c->lock);
        int t = c->next_task++;
        pthread_mutex_unlock(&c->lock);

        int y_start = t * ROWS_PER_TASK;
        if (y_start >= H) break;
        int y_end = y_start + ROWS_PER_TASK;
        if (y_end > H) y_end = H;

        int h_len = y_end - y_start + 2;
        
        // 1. 针对当前块，精准计算所需的模糊行（绝不越界，绝不使用未初始化数据）
        for (int i = 0; i < h_len; i++) {
            int y = y_start - 1 + i;
            if (y < 0) y = 0;
            if (y >= H) y = H - 1;

            for (int k = 0; k < 5; k++) {
                int ry = y - 2 + k;
                if (ry < 0) ry = 0;
                if (ry >= H) ry = H - 1;
                const uint8_t *src = pad + (size_t)(ry + 2) * Wpad;
                uint16_t *dst = tmp_row + k * W;
                for (int x = 0; x < W; x++) {
                    dst[x] = (uint16_t)(src[x] + 4 * src[x+1] + 6 * src[x+2] + 4 * src[x+3] + src[x+4]);
                }
            }
            for (int x = 0; x < W; x++) {
                int sum = tmp_row[x] + 4 * tmp_row[W + x] + 6 * tmp_row[2*W + x] + 4 * tmp_row[3*W + x] + tmp_row[4*W + x];
                blur_rows[i][x] = (uint8_t)((sum + 128) >> 8);
            }
        }

        // 2. 计算 Sobel 和 s
        for (int y = y_start; y < y_end; y++) {
            int idx = y - y_start + 1;
            uint8_t *b0 = blur_rows[idx - 1];
            uint8_t *b1 = blur_rows[idx];
            uint8_t *b2 = blur_rows[idx + 1];

            int32_t *p_s = s_buf + ((y - y_start) % 3) * W;
            int16_t *p_gx = gx_buf + ((y - y_start) % 3) * W;
            int16_t *p_gy = gy_buf + ((y - y_start) % 3) * W;

            for (int x = 0; x < W; x++) {
                int xm = x == 0 ? 0 : x - 1;
                int xp = x + 1 >= W ? W - 1 : x + 1;
                int gx = (b0[xp] + 2*b1[xp] + b2[xp]) - (b0[xm] + 2*b1[xm] + b2[xm]);
                int gy = (b2[xm] + 2*b2[x] + b2[xp]) - (b0[xm] + 2*b0[x] + b0[xp]);
                p_s[x] = gx * gx + gy * gy;
                p_gx[x] = (int16_t)gx;
                p_gy[x] = (int16_t)gy;
            }
        }

        // 3. 直方图和 NMS
        for (int y = y_start; y < y_end; y++) {
            int idx = (y - y_start) % 3;
            int32_t *s_curr = s_buf + idx * W;
            int32_t *s_prev = s_buf + ((y - y_start - 1 + 3) % 3) * W;
            int32_t *s_next = s_buf + ((y - y_start + 1) % 3) * W;
            int16_t *gx_curr = gx_buf + idx * W;
            int16_t *gy_curr = gy_buf + idx * W;

            for (int x = 0; x < W; x++) {
                int32_t v = s_curr[x];
                int m = (v > 65025) ? 255 : (int)sqrtf((float)v);
                lhist[m]++;
            }

            int ty = (y / TILE) * TW;
            for (int x = 0; x < W; x++) {
                int32_t v = s_curr[x];
                if (v < EDGE_T * EDGE_T) continue;
                int g = gx_curr[x], h = gy_curr[x];
                int ax = g < 0 ? -g : g;
                int ay = h < 0 ? -h : h;
                int32_t a = 0, b_val = 0;
                
                if (12 * ay <= 5 * ax) {
                    a = x > 0 ? s_curr[x-1] : 0;
                    b_val = x < W-1 ? s_curr[x+1] : 0;
                } else if (12 * ax <= 5 * ay) {
                    a = s_prev[x];
                    b_val = s_next[x];
                } else if ((g > 0) == (h > 0)) {
                    a = x > 0 ? s_prev[x-1] : 0;
                    b_val = x < W-1 ? s_next[x+1] : 0;
                } else {
                    a = x < W-1 ? s_prev[x+1] : 0;
                    b_val = x > 0 ? s_next[x-1] : 0;
                }
                if (v > a && v >= b_val) ltiles[ty + x / TILE]++;
            }
        }
    }

    for (int i = 0; i < ROWS_PER_TASK + 2; i++) free(blur_rows[i]);
    free(blur_rows);
    free(tmp_row); free(b_buf); free(s_buf); free(gx_buf); free(gy_buf);
    return NULL;
}

void run_kernel(const uint8_t *img, int W, int H, uint32_t hist[256], uint32_t *tiles) {
    Ctx c;
    c.W = W; c.H = H;
    c.Wpad = W + 4;
    c.Hpad = H + 4;
    c.TW = (W + TILE - 1) / TILE;
    c.TH = (H + TILE - 1) / TILE;
    c.next_task = 0;
    c.tid_counter = 0;
    pthread_mutex_init(&c.lock, NULL);

    uint8_t *pad = malloc((size_t)c.Wpad * c.Hpad);
    if (!pad) abort();

    for (int y = 0; y < c.Hpad; y++) {
        int src_y = y - 2;
        if (src_y < 0) src_y = 0;
        if (src_y >= H) src_y = H - 1;
        const uint8_t *src_row = img + (size_t)src_y * W;
        uint8_t *dst_row = pad + (size_t)y * c.Wpad;
        for (int x = 0; x < c.Wpad; x++) {
            int src_x = x - 2;
            if (src_x < 0) src_x = 0;
            if (src_x >= W) src_x = W - 1;
            dst_row[x] = src_row[src_x];
        }
    }
    c.pad = pad;

    c.hist = calloc((size_t)NTHREADS * 256, sizeof(uint32_t));
    c.tiles = calloc((size_t)NTHREADS * c.TW * c.TH, sizeof(uint32_t));
    if (!c.hist || !c.tiles) abort();

    pthread_t th[NTHREADS];
    for (int i = 0; i < NTHREADS; i++) pthread_create(&th[i], NULL, worker, &c);
    for (int i = 0; i < NTHREADS; i++) pthread_join(th[i], NULL);

    for (int k = 0; k < 256; k++) {
        uint32_t v = 0;
        for (int i = 0; i < NTHREADS; i++) v += c.hist[(size_t)i * 256 + k];
        hist[k] = v;
    }

    int nt = c.TW * c.TH;
    for (int i = 0; i < nt; i++) {
        uint32_t v = 0;
        for (int k = 0; k < NTHREADS; k++) v += c.tiles[(size_t)k * nt + i];
        tiles[i] = v;
    }

    free(pad);
    free(c.hist);
    free(c.tiles);
    pthread_mutex_destroy(&c.lock);
}