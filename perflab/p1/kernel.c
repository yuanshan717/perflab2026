#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include "kernel.h"

#define TILE 32
#define EDGE_T 64
#define NTHREADS 4
#define ROWS_PER_TASK 32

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

    uint16_t *row_tmp = malloc(5 * W * sizeof(uint16_t));
    uint8_t *b = malloc(3 * W);
    int32_t *s_rows = malloc(3 * W * sizeof(int32_t));
    int16_t *gx_curr = malloc(W * sizeof(int16_t));
    int16_t *gy_curr = malloc(W * sizeof(int16_t));
    
    if (!row_tmp || !b || !s_rows || !gx_curr || !gy_curr) abort();

    int32_t *s0 = s_rows;
    int32_t *s1 = s_rows + W;
    int32_t *s2 = s_rows + 2 * W;

    for (;;) {
        pthread_mutex_lock(&c->lock);
        int t = c->next_task++;
        pthread_mutex_unlock(&c->lock);

        int y_start = t * ROWS_PER_TASK;
        if (y_start >= H) break;
        int y_end = y_start + ROWS_PER_TASK;
        if (y_end > H) y_end = H;

        for (int y = y_start - 1; y <= y_end; y++) {
            if (y < 0 || y >= H) continue;

            int ym = y == 0 ? 0 : y - 1;
            int yp = y + 1 >= H ? H - 1 : y + 1;
            
            for (int d = -1; d <= 1; d++) {
                int ry = (d == -1) ? ym : (d == 0 ? y : yp);
                for (int k = 0; k < 5; k++) {
                    const uint8_t *src = pad + (size_t)(ry + k) * Wpad;
                    uint16_t *dst = row_tmp + (size_t)k * W;
                    for (int x = 0; x < W; x++) {
                        dst[x] = (uint16_t)(src[x] + 4*src[x+1] + 6*src[x+2] + 4*src[x+3] + src[x+4]);
                    }
                }
                uint8_t *out_b = b + (size_t)(d + 1) * W;
                for (int x = 0; x < W; x++) {
                    int sum = row_tmp[x] + 4*row_tmp[W + x] + 6*row_tmp[2*W + x] + 4*row_tmp[3*W + x] + row_tmp[4*W + x];
                    out_b[x] = (uint8_t)((sum + 128) >> 8);
                }
            }

            const uint8_t *b0 = b;
            const uint8_t *b1 = b + W;
            const uint8_t *b2 = b + 2*W;
            
            int32_t *target_s = (y == y_start - 1) ? s0 : (y == y_start ? s1 : s2);
            for (int x = 0; x < W; x++) {
                int xm = x == 0 ? 0 : x - 1;
                int xp = x + 1 >= W ? W - 1 : x + 1;
                int gx = (b0[xp] + 2*b1[xp] + b2[xp]) - (b0[xm] + 2*b1[xm] + b2[xm]);
                int gy = (b2[xm] + 2*b2[x] + b2[xp]) - (b0[xm] + 2*b0[x] + b0[xp]);
                target_s[x] = gx*gx + gy*gy;
                if (y == y_start) {
                    gx_curr[x] = (int16_t)gx;
                    gy_curr[x] = (int16_t)gy;
                }
            }
        }

        for (int y = y_start; y < y_end; y++) {
            int32_t *s_prev = (y == y_start) ? s0 : s0;
            int32_t *s_curr = (y == y_start) ? s1 : s0;
            int32_t *s_next = (y == y_start) ? s2 : s2;
            
            if (y > y_start) {
                int32_t *tmp = s0; s0 = s1; s1 = s2; s2 = tmp;
                s_prev = s0; s_curr = s1; s_next = s2;
                
                int next_y = y + 1;
                if (next_y < y_end) {
                    int ym = next_y == 0 ? 0 : next_y - 1;
                    int yp = next_y + 1 >= H ? H - 1 : next_y + 1;
                    for (int d = -1; d <= 1; d++) {
                        int ry = (d == -1) ? ym : (d == 0 ? next_y : yp);
                        for (int k = 0; k < 5; k++) {
                            const uint8_t *src = pad + (size_t)(ry + k) * Wpad;
                            uint16_t *dst = row_tmp + (size_t)k * W;
                            for (int x = 0; x < W; x++) {
                                dst[x] = (uint16_t)(src[x] + 4*src[x+1] + 6*src[x+2] + 4*src[x+3] + src[x+4]);
                            }
                        }
                        uint8_t *out_b = b + (size_t)(d + 1) * W;
                        for (int x = 0; x < W; x++) {
                            int sum = row_tmp[x] + 4*row_tmp[W + x] + 6*row_tmp[2*W + x] + 4*row_tmp[3*W + x] + row_tmp[4*W + x];
                            out_b[x] = (uint8_t)((sum + 128) >> 8);
                        }
                    }
                    
                    const uint8_t *b0 = b;
                    const uint8_t *b1 = b + W;
                    const uint8_t *b2 = b + 2*W;
                    for (int x = 0; x < W; x++) {
                        int xm = x == 0 ? 0 : x - 1;
                        int xp = x + 1 >= W ? W - 1 : x + 1;
                        int gx = (b0[xp] + 2*b1[xp] + b2[xp]) - (b0[xm] + 2*b1[xm] + b2[xm]);
                        int gy = (b2[xm] + 2*b2[x] + b2[xp]) - (b0[xm] + 2*b0[x] + b0[xp]);
                        s_next[x] = gx*gx + gy*gy;
                        gx_curr[x] = (int16_t)gx;
                        gy_curr[x] = (int16_t)gy;
                    }
                }
            }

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

    free(row_tmp); free(b); free(s_rows);
    free(gx_curr); free(gy_curr);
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