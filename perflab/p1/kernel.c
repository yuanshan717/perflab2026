#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include "kernel.h"

#define TILE 32
#define EDGE_T 64
#define NT 4

static const int G[5] = {1, 4, 6, 4, 1};

typedef struct {
    const uint8_t *img;
    int W, H;
    int y0, y1;
    uint32_t hist[256];
    uint32_t *tiles;
    int TW;
} Task;

static void *worker(void *arg)
{
    Task *t = (Task *)arg;
    int W = t->W, H = t->H;
    int y0 = t->y0, y1 = t->y1;
    int TW = t->TW;
    uint32_t *tiles = t->tiles;

    int bw = W + 4;
    int bh = (y1 - y0) + 4;
    int *b = (int *)malloc((size_t)bw * bh * sizeof(int));
    int *gxbuf = (int *)malloc((size_t)W * 3 * sizeof(int));
    int *gybuf = (int *)malloc((size_t)W * 3 * sizeof(int));
    int *sbuf = (int *)malloc((size_t)W * 3 * sizeof(int));
    if (!b || !gxbuf || !gybuf || !sbuf) abort();

    for (int yy = 0; yy < bh; yy++) {
        int sy = yy - 2 + y0;
        if (sy < 0) sy = 0;
        if (sy >= H) sy = H - 1;
        const uint8_t *row = t->img + (size_t)sy * W;
        int *dst = b + (size_t)yy * bw;
        dst[0] = row[0];
        dst[1] = row[0];
        for (int x = 0; x < W; x++) dst[x + 2] = row[x];
        dst[W + 2] = row[W - 1];
        dst[W + 3] = row[W - 1];
    }

    for (int yy = 0; yy < bh; yy++) {
        int *row = b + (size_t)yy * bw;
        int *out = row + 2;
        for (int x = 0; x < W; x++) {
            int s = 0;
            for (int dx = 0; dx < 5; dx++) s += G[dx] * row[x + dx];
            out[x] = s;
        }
    }

    for (int yy = 0; yy < bh; yy++) {
        int *row = b + (size_t)yy * bw;
        for (int x = 0; x < W; x++) {
            int s = 0;
            for (int dy = 0; dy < 5; dy++) s += G[dy] * row[(size_t)(yy - 2 + dy) * bw + x + 2];
            b[(size_t)yy * bw + x + 2] = (s + 128) >> 8;
        }
    }

    for (int i = 0; i < 256; i++) t->hist[i] = 0;

    int *prev_gx = gxbuf, *cur_gx = gxbuf + W, *next_gx = gxbuf + 2 * W;
    int *prev_gy = gybuf, *cur_gy = gybuf + W, *next_gy = gybuf + 2 * W;
    int *prev_s = sbuf, *cur_s = sbuf + W, *next_s = sbuf + 2 * W;

    for (int y = y0 - 1; y <= y1; y++) {
        int yy = y - y0 + 2;
        int y0c = yy - 1 < 0 ? 0 : yy - 1;
        int y2c = yy + 1 >= bh ? bh - 1 : yy + 1;
        int *r0 = b + (size_t)y0c * bw;
        int *r1 = b + (size_t)yy * bw;
        int *r2 = b + (size_t)y2c * bw;

        for (int x = 0; x < W; x++) {
            int x0 = x, x2 = x + 4;
            int xm = x + 1;
            int gx = (r0[x2] + 2 * r1[x2] + r2[x2]) - (r0[x0] + 2 * r1[x0] + r2[x0]);
            int gy = (r2[x0] + 2 * r2[xm] + r2[x2]) - (r0[x0] + 2 * r0[xm] + r0[x2]);
            int s = gx * gx + gy * gy;
            cur_gx[x] = gx;
            cur_gy[x] = gy;
            cur_s[x] = s;
        }

        int valid = (y >= y0 && y < y1);
        int has_prev = (y - 1 >= 0);
        int has_next = (y + 1 < H);

        if (valid) {
            for (int x = 0; x < W; x++) {
                int v = cur_s[x];
                int m;
                if (v > 65025) m = 255;
                else m = (int)sqrtf((float)v);
                t->hist[m]++;

                if (v < EDGE_T * EDGE_T) continue;
                int gx = cur_gx[x], gy = cur_gy[x];
                int ax = gx < 0 ? -gx : gx;
                int ay = gy < 0 ? -gy : gy;
                int a, bb;
                if (12 * ay <= 5 * ax) {
                    a = x > 0 ? cur_s[x - 1] : 0;
                    bb = x < W - 1 ? cur_s[x + 1] : 0;
                } else if (12 * ax <= 5 * ay) {
                    a = has_prev ? prev_s[x] : 0;
                    bb = has_next ? next_s[x] : 0;
                } else if ((gx > 0) == (gy > 0)) {
                    a = (has_prev && x > 0) ? prev_s[x - 1] : 0;
                    bb = (has_next && x < W - 1) ? next_s[x + 1] : 0;
                } else {
                    a = (has_prev && x < W - 1) ? prev_s[x + 1] : 0;
                    bb = (has_next && x > 0) ? next_s[x - 1] : 0;
                }
                if (v > a && v >= bb)
                    tiles[(y / TILE) * TW + x / TILE]++;
            }
        }

        int *tmp;
        tmp = prev_gx; prev_gx = cur_gx; cur_gx = next_gx; next_gx = tmp;
        tmp = prev_gy; prev_gy = cur_gy; cur_gy = next_gy; next_gy = tmp;
        tmp = prev_s; prev_s = cur_s; cur_s = next_s; next_s = tmp;
    }

    free(b);
    free(gxbuf);
    free(gybuf);
    free(sbuf);
    return NULL;
}

void run_kernel(const uint8_t *img, int W, int H, uint32_t hist[256], uint32_t *tiles)
{
    int TW = (W + TILE - 1) / TILE;
    int TH = (H + TILE - 1) / TILE;
    int nt = TW * TH;
    for (int i = 0; i < nt; i++) tiles[i] = 0;

    int nthreads = H < NT ? H : NT;
    pthread_t th[NT];
    Task tasks[NT];
    int per = H / nthreads;
    int rem = H % nthreads;
    int cur = 0;
    for (int i = 0; i < nthreads; i++) {
        tasks[i].img = img;
        tasks[i].W = W;
        tasks[i].H = H;
        tasks[i].y0 = cur;
        cur += per + (i < rem ? 1 : 0);
        tasks[i].y1 = cur;
        tasks[i].tiles = (uint32_t *)calloc(nt, sizeof(uint32_t));
        tasks[i].TW = TW;
        pthread_create(&th[i], NULL, worker, &tasks[i]);
    }
    for (int i = 0; i < nthreads; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < 256; i++) hist[i] = 0;
    for (int i = 0; i < nthreads; i++) {
        for (int j = 0; j < 256; j++) hist[j] += tasks[i].hist[j];
        for (int j = 0; j < nt; j++) tiles[j] += tasks[i].tiles[j];
        free(tasks[i].tiles);
    }
}