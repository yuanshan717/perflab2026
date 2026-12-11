#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <immintrin.h>

#if defined(__GNUC__)
#pragma GCC target("avx512f,avx512vnni")
#endif

#define BLOCK 64

typedef struct {
    int t;
    int slot;
    int g;
} Sel;

typedef struct {
    int e;
    int n0;
    int n1;
} Task;

typedef struct {
    int T, N, K, shift;
    const int8_t *X;
    const int8_t *W;
    const int32_t *mult;
    int8_t *Y;
    const uint8_t *expert;
    const uint8_t *gate;
    int32_t *xsum;
    int64_t *V;
    int cnt[8];
    int start[8];
    Sel *sel;
    Task *tasks;
    int nt;
    int next;
} Ctx;

static inline void tile4x4(
    const int8_t *w0, const int8_t *w1, const int8_t *w2, const int8_t *w3,
    int32_t m0, int32_t m1, int32_t m2, int32_t m3,
    const int8_t *x0, const int8_t *x1, const int8_t *x2, const int8_t *x3,
    int32_t xs0, int32_t xs1, int32_t xs2, int32_t xs3,
    int slot0, int slot1, int slot2, int slot3,
    int g0, int g1, int g2, int g3,
    int64_t *V, int N, int n, int K, int shift, int64_t round)
{
    __m512i acc00 = _mm512_setzero_si512();
    __m512i acc01 = _mm512_setzero_si512();
    __m512i acc02 = _mm512_setzero_si512();
    __m512i acc03 = _mm512_setzero_si512();
    __m512i acc10 = _mm512_setzero_si512();
    __m512i acc11 = _mm512_setzero_si512();
    __m512i acc12 = _mm512_setzero_si512();
    __m512i acc13 = _mm512_setzero_si512();
    __m512i acc20 = _mm512_setzero_si512();
    __m512i acc21 = _mm512_setzero_si512();
    __m512i acc22 = _mm512_setzero_si512();
    __m512i acc23 = _mm512_setzero_si512();
    __m512i acc30 = _mm512_setzero_si512();
    __m512i acc31 = _mm512_setzero_si512();
    __m512i acc32 = _mm512_setzero_si512();
    __m512i acc33 = _mm512_setzero_si512();

    const __m512i sign = _mm512_set1_epi8((char)0x80);

    int k = 0;
    for (; k + 64 <= K; k += 64) {
        __m512i wv0 = _mm512_loadu_si512((const void *)(w0 + k));
        __m512i wv1 = _mm512_loadu_si512((const void *)(w1 + k));
        __m512i wv2 = _mm512_loadu_si512((const void *)(w2 + k));
        __m512i wv3 = _mm512_loadu_si512((const void *)(w3 + k));
        __m512i a0 = _mm512_xor_si512(wv0, sign);
        __m512i a1 = _mm512_xor_si512(wv1, sign);
        __m512i a2 = _mm512_xor_si512(wv2, sign);
        __m512i a3 = _mm512_xor_si512(wv3, sign);
        __m512i xv0 = _mm512_loadu_si512((const void *)(x0 + k));
        __m512i xv1 = _mm512_loadu_si512((const void *)(x1 + k));
        __m512i xv2 = _mm512_loadu_si512((const void *)(x2 + k));
        __m512i xv3 = _mm512_loadu_si512((const void *)(x3 + k));

        acc00 = _mm512_dpbusd_epi32(acc00, a0, xv0);
        acc01 = _mm512_dpbusd_epi32(acc01, a0, xv1);
        acc02 = _mm512_dpbusd_epi32(acc02, a0, xv2);
        acc03 = _mm512_dpbusd_epi32(acc03, a0, xv3);
        acc10 = _mm512_dpbusd_epi32(acc10, a1, xv0);
        acc11 = _mm512_dpbusd_epi32(acc11, a1, xv1);
        acc12 = _mm512_dpbusd_epi32(acc12, a1, xv2);
        acc13 = _mm512_dpbusd_epi32(acc13, a1, xv3);
        acc20 = _mm512_dpbusd_epi32(acc20, a2, xv0);
        acc21 = _mm512_dpbusd_epi32(acc21, a2, xv1);
        acc22 = _mm512_dpbusd_epi32(acc22, a2, xv2);
        acc23 = _mm512_dpbusd_epi32(acc23, a2, xv3);
        acc30 = _mm512_dpbusd_epi32(acc30, a3, xv0);
        acc31 = _mm512_dpbusd_epi32(acc31, a3, xv1);
        acc32 = _mm512_dpbusd_epi32(acc32, a3, xv2);
        acc33 = _mm512_dpbusd_epi32(acc33, a3, xv3);
    }

    if (k < K) {
        int rem = K - k;
        __mmask64 mask = (__mmask64)((1ULL << rem) - 1);
        __m512i wv0 = _mm512_maskz_loadu_epi8(mask, w0 + k);
        __m512i wv1 = _mm512_maskz_loadu_epi8(mask, w1 + k);
        __m512i wv2 = _mm512_maskz_loadu_epi8(mask, w2 + k);
        __m512i wv3 = _mm512_maskz_loadu_epi8(mask, w3 + k);
        __m512i a0 = _mm512_xor_si512(wv0, sign);
        __m512i a1 = _mm512_xor_si512(wv1, sign);
        __m512i a2 = _mm512_xor_si512(wv2, sign);
        __m512i a3 = _mm512_xor_si512(wv3, sign);
        __m512i xv0 = _mm512_maskz_loadu_epi8(mask, x0 + k);
        __m512i xv1 = _mm512_maskz_loadu_epi8(mask, x1 + k);
        __m512i xv2 = _mm512_maskz_loadu_epi8(mask, x2 + k);
        __m512i xv3 = _mm512_maskz_loadu_epi8(mask, x3 + k);

        acc00 = _mm512_dpbusd_epi32(acc00, a0, xv0);
        acc01 = _mm512_dpbusd_epi32(acc01, a0, xv1);
        acc02 = _mm512_dpbusd_epi32(acc02, a0, xv2);
        acc03 = _mm512_dpbusd_epi32(acc03, a0, xv3);
        acc10 = _mm512_dpbusd_epi32(acc10, a1, xv0);
        acc11 = _mm512_dpbusd_epi32(acc11, a1, xv1);
        acc12 = _mm512_dpbusd_epi32(acc12, a1, xv2);
        acc13 = _mm512_dpbusd_epi32(acc13, a1, xv3);
        acc20 = _mm512_dpbusd_epi32(acc20, a2, xv0);
        acc21 = _mm512_dpbusd_epi32(acc21, a2, xv1);
        acc22 = _mm512_dpbusd_epi32(acc22, a2, xv2);
        acc23 = _mm512_dpbusd_epi32(acc23, a2, xv3);
        acc30 = _mm512_dpbusd_epi32(acc30, a3, xv0);
        acc31 = _mm512_dpbusd_epi32(acc31, a3, xv1);
        acc32 = _mm512_dpbusd_epi32(acc32, a3, xv2);
        acc33 = _mm512_dpbusd_epi32(acc33, a3, xv3);
    }

#define OUT(r,c,ac,xs,slot,g,mm) do { \
    int32_t aa = _mm512_reduce_add_epi32(ac); \
    int32_t dot = aa - 128 * (xs); \
    int64_t v = ((int64_t)dot * (mm) + round) >> shift; \
    V[(long)(slot) * N + (n + (r))] = (int64_t)(g) * v; \
} while (0)

    OUT(0,0,acc00,xs0,slot0,g0,m0);
    OUT(0,1,acc01,xs1,slot1,g1,m0);
    OUT(0,2,acc02,xs2,slot2,g2,m0);
    OUT(0,3,acc03,xs3,slot3,g3,m0);
    OUT(1,0,acc10,xs0,slot0,g0,m1);
    OUT(1,1,acc11,xs1,slot1,g1,m1);
    OUT(1,2,acc12,xs2,slot2,g2,m1);
    OUT(1,3,acc13,xs3,slot3,g3,m1);
    OUT(2,0,acc20,xs0,slot0,g0,m2);
    OUT(2,1,acc21,xs1,slot1,g1,m2);
    OUT(2,2,acc22,xs2,slot2,g2,m2);
    OUT(2,3,acc23,xs3,slot3,g3,m2);
    OUT(3,0,acc30,xs0,slot0,g0,m3);
    OUT(3,1,acc31,xs1,slot1,g1,m3);
    OUT(3,2,acc32,xs2,slot2,g2,m3);
    OUT(3,3,acc33,xs3,slot3,g3,m3);

#undef OUT
}

static inline void tile_any(
    int R, int C,
    const int8_t **wptr, const int32_t *mptr,
    const int8_t **xptr, const int32_t *xsptr,
    const int *slotptr, const int *gptr,
    int64_t *V, int N, int n, int K, int shift, int64_t round)
{
    __m512i acc[4][4];
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            acc[r][c] = _mm512_setzero_si512();
        }
    }

    const __m512i sign = _mm512_set1_epi8((char)0x80);

    int k = 0;
    for (; k + 64 <= K; k += 64) {
        __m512i a[4], xv[4];
        for (int r = 0; r < R; r++) {
            __m512i wv = _mm512_loadu_si512((const void *)(wptr[r] + k));
            a[r] = _mm512_xor_si512(wv, sign);
        }
        for (int c = 0; c < C; c++) {
            xv[c] = _mm512_loadu_si512((const void *)(xptr[c] + k));
        }
        for (int r = 0; r < R; r++) {
            for (int c = 0; c < C; c++) {
                acc[r][c] = _mm512_dpbusd_epi32(acc[r][c], a[r], xv[c]);
            }
        }
    }

    if (k < K) {
        int rem = K - k;
        __mmask64 mask = (__mmask64)((1ULL << rem) - 1);
        __m512i a[4], xv[4];
        for (int r = 0; r < R; r++) {
            __m512i wv = _mm512_maskz_loadu_epi8(mask, wptr[r] + k);
            a[r] = _mm512_xor_si512(wv, sign);
        }
        for (int c = 0; c < C; c++) {
            xv[c] = _mm512_maskz_loadu_epi8(mask, xptr[c] + k);
        }
        for (int r = 0; r < R; r++) {
            for (int c = 0; c < C; c++) {
                acc[r][c] = _mm512_dpbusd_epi32(acc[r][c], a[r], xv[c]);
            }
        }
    }

    for (int r = 0; r < R; r++) {
        for (int c = 0; c < C; c++) {
            int32_t aa = _mm512_reduce_add_epi32(acc[r][c]);
            int32_t dot = aa - 128 * xsptr[c];
            int64_t v = ((int64_t)dot * mptr[r] + round) >> shift;
            V[(long)slotptr[c] * N + (n + r)] = (int64_t)gptr[c] * v;
        }
    }
}

static void compute_task(Ctx *ctx, Task *task)
{
    int e = task->e;
    int n0 = task->n0;
    int n1 = task->n1;
    int cnt = ctx->cnt[e];
    Sel *sel = ctx->sel + ctx->start[e];
    const int8_t *We = ctx->W + (long)e * ctx->N * ctx->K;
    const int32_t *multe = ctx->mult + (long)e * ctx->N;
    int N = ctx->N;
    int K = ctx->K;
    int shift = ctx->shift;
    int64_t round = 1LL << (shift - 1);
    int64_t *V = ctx->V;
    const int8_t *X = ctx->X;
    int32_t *xsum = ctx->xsum;

    for (int n = n0; n < n1; ) {
        int R = n1 - n;
        if (R > 4) R = 4;

        const int8_t *wptr[4];
        int32_t mptr[4];
        for (int r = 0; r < R; r++) {
            wptr[r] = We + (long)(n + r) * K;
            mptr[r] = multe[n + r];
        }

        int c = 0;
        for (; c + 4 <= cnt; c += 4) {
            Sel *s0 = sel + c;
            Sel *s1 = sel + c + 1;
            Sel *s2 = sel + c + 2;
            Sel *s3 = sel + c + 3;
            const int8_t *x0 = X + (long)s0->t * K;
            const int8_t *x1 = X + (long)s1->t * K;
            const int8_t *x2 = X + (long)s2->t * K;
            const int8_t *x3 = X + (long)s3->t * K;

            if (R == 4) {
                tile4x4(wptr[0], wptr[1], wptr[2], wptr[3],
                        mptr[0], mptr[1], mptr[2], mptr[3],
                        x0, x1, x2, x3,
                        xsum[s0->t], xsum[s1->t], xsum[s2->t], xsum[s3->t],
                        s0->slot, s1->slot, s2->slot, s3->slot,
                        s0->g, s1->g, s2->g, s3->g,
                        V, N, n, K, shift, round);
            } else {
                const int8_t *xptr[4] = {x0, x1, x2, x3};
                int32_t xsptr[4] = {xsum[s0->t], xsum[s1->t], xsum[s2->t], xsum[s3->t]};
                int slotptr[4] = {s0->slot, s1->slot, s2->slot, s3->slot};
                int gptr[4] = {s0->g, s1->g, s2->g, s3->g};
                tile_any(R, 4, wptr, mptr, xptr, xsptr, slotptr, gptr,
                         V, N, n, K, shift, round);
            }
        }

        int C = cnt - c;
        if (C > 0) {
            const int8_t *xptr[4];
            int32_t xsptr[4];
            int slotptr[4];
            int gptr[4];
            for (int j = 0; j < C; j++) {
                Sel *s = sel + c + j;
                xptr[j] = X + (long)s->t * K;
                xsptr[j] = xsum[s->t];
                slotptr[j] = s->slot;
                gptr[j] = s->g;
            }
            tile_any(R, C, wptr, mptr, xptr, xsptr, slotptr, gptr,
                     V, N, n, K, shift, round);
        }

        n += R;
    }
}

static void *worker(void *p)
{
    Ctx *ctx = (Ctx *)p;
    for (;;) {
        int idx = __atomic_fetch_add(&ctx->next, 1, __ATOMIC_RELAXED);
        if (idx >= ctx->nt) break;
        compute_task(ctx, &ctx->tasks[idx]);
    }
    return 0;
}

static void merge_range(Ctx *ctx, int t0, int t1)
{
    int N = ctx->N;
    int64_t *V = ctx->V;
    int8_t *Y = ctx->Y;
    for (int t = t0; t < t1; t++) {
        int64_t *v0 = V + (long)(2 * t) * N;
        int64_t *v1 = V + (long)(2 * t + 1) * N;
        int8_t *y = Y + (long)t * N;
        for (int n = 0; n < N; n++) {
            int64_t s = (v0[n] + v1[n] + 128) >> 8;
            if (s < -128) s = -128;
            else if (s > 127) s = 127;
            y[n] = (int8_t)s;
        }
    }
}

typedef struct {
    Ctx *ctx;
    int t0;
    int t1;
} MergeArg;

static void *merge_worker(void *p)
{
    MergeArg *a = (MergeArg *)p;
    merge_range(a->ctx, a->t0, a->t1);
    return 0;
}

void run_kernel(int T, int N, int K, const int8_t *X, const int8_t *W, const int32_t *mult, int shift,
                const uint8_t *expert, const uint8_t *gate, int8_t *Y)
{
    Ctx ctx;
    ctx.T = T;
    ctx.N = N;
    ctx.K = K;
    ctx.shift = shift;
    ctx.X = X;
    ctx.W = W;
    ctx.mult = mult;
    ctx.Y = Y;
    ctx.expert = expert;
    ctx.gate = gate;

    int32_t *xsum = (int32_t *)malloc((size_t)T * sizeof(int32_t));
    for (int t = 0; t < T; t++) {
        int32_t s = 0;
        const int8_t *x = X + (long)t * K;
        for (int k = 0; k < K; k++) s += x[k];
        xsum[t] = s;
    }
    ctx.xsum = xsum;

    int64_t *V = (int64_t *)malloc((size_t)T * 2 * N * sizeof(int64_t));
    ctx.V = V;

    int cnt[8] = {0};
    for (int s = 0; s < 2 * T; s++) cnt[expert[s]]++;

    int start[8];
    int pos[8] = {0};
    int acc = 0;
    for (int e = 0; e < 8; e++) {
        start[e] = acc;
        acc += cnt[e];
        ctx.cnt[e] = cnt[e];
        ctx.start[e] = start[e];
    }

    Sel *sel = (Sel *)malloc((size_t)T * 2 * sizeof(Sel));
    for (int s = 0; s < 2 * T; s++) {
        int e = expert[s];
        int idx = start[e] + pos[e]++;
        sel[idx].t = s >> 1;
        sel[idx].slot = s;
        sel[idx].g = gate[s];
    }
    ctx.sel = sel;

    int max_tasks = 8 * ((N + BLOCK - 1) / BLOCK);
    Task *tasks = (Task *)malloc((size_t)max_tasks * sizeof(Task));
    int nt = 0;
    for (int e = 0; e < 8; e++) {
        if (ctx.cnt[e] > 0) {
            for (int n0 = 0; n0 < N; n0 += BLOCK) {
                int n1 = n0 + BLOCK;
                if (n1 > N) n1 = N;
                tasks[nt].e = e;
                tasks[nt].n0 = n0;
                tasks[nt].n1 = n1;
                nt++;
            }
        }
    }
    ctx.tasks = tasks;
    ctx.nt = nt;

    if (nt <= 1 || (long)T * N * K < 5000000) {
        for (int i = 0; i < nt; i++) compute_task(&ctx, &tasks[i]);
    } else {
        ctx.next = 0;
        pthread_t th[4];
        for (int i = 0; i < 4; i++) pthread_create(&th[i], 0, worker, &ctx);
        for (int i = 0; i < 4; i++) pthread_join(th[i], 0);
    }

    if ((long)T * N < 200000) {
        merge_range(&ctx, 0, T);
    } else {
        pthread_t mth[4];
        MergeArg marg[4];
        for (int i = 0; i < 4; i++) {
            marg[i].ctx = &ctx;
            marg[i].t0 = i * T / 4;
            marg[i].t1 = (i + 1) * T / 4;
            pthread_create(&mth[i], 0, merge_worker, &marg[i]);
        }
        for (int i = 0; i < 4; i++) pthread_join(mth[i], 0);
    }

    free(tasks);
    free(sel);
    free(V);
    free(xsum);
}