#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include "kernel.h"

#define TILE    32
#define EDGE_T  64
#define NT      4
#define NH      8
#define NB      4
#define NS      4
#define BAND    64
#define NHIST   8

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define DSH_AVX2 1
#include <immintrin.h>
#else
#define DSH_AVX2 0
#endif

static int g_avx2 = 0;

typedef struct {
    const uint8_t *img;
    int W, H, TW, TH;
    int sh;
    int nstripes;
    int next;
    uint32_t *tiles;
} Ctx;

typedef struct {
    const Ctx *c;
    int W, H, TW;
    uint16_t *hbuf;
    uint8_t  *bbuf;
    int32_t  *sbuf;
    uint8_t  *dbuf;
    int32_t  *zrow;
    uint32_t  lhist[NHIST][256];
    uint32_t *ltiles;
    int next_h, next_b;
} Work;

static inline int cl(int v, int hi) {
    return v < 0 ? 0 : (v > hi ? hi : v);
}

static inline uint8_t dir_code(int gx, int gy) {
    int ax = gx < 0 ? -gx : gx;
    int ay = gy < 0 ? -gy : gy;
    if (12 * ay <= 5 * ax) return 0;
    if (12 * ax <= 5 * ay) return 1;
    return (uint8_t)((gx ^ gy) < 0 ? 3 : 2);
}

static void h_row_scalar(const uint8_t *restrict src,
                         uint16_t *restrict dst, int W) {
    if (W >= 8) {
        dst[0] = (uint16_t)(11 * src[0] + 4 * src[1] + src[2]);
        dst[1] = (uint16_t)(5 * src[0] + 6 * src[1] + 4 * src[2] + src[3]);
        for (int x = 2; x < W - 2; x++)
            dst[x] = (uint16_t)(src[x-2] + 4 * src[x-1] + 6 * src[x]
                              + 4 * src[x+1] + src[x+2]);
        dst[W-2] = (uint16_t)(src[W-4] + 4 * src[W-3] + 6 * src[W-2] + 5 * src[W-1]);
        dst[W-1] = (uint16_t)(src[W-3] + 4 * src[W-2] + 11 * src[W-1]);
    } else {
        for (int x = 0; x < W; x++) {
            int a = x >= 2 ? x - 2 : 0;
            int b = x >= 1 ? x - 1 : 0;
            int d = x + 1 < W ? x + 1 : W - 1;
            int e = x + 2 < W ? x + 2 : W - 1;
            dst[x] = (uint16_t)(src[a] + 4 * src[b] + 6 * src[x]
                              + 4 * src[d] + src[e]);
        }
    }
}

static void b_row_scalar(const uint16_t *restrict h0,
                         const uint16_t *restrict h1,
                         const uint16_t *restrict h2,
                         const uint16_t *restrict h3,
                         const uint16_t *restrict h4,
                         uint8_t *restrict dst, int W) {
    for (int x = 0; x < W; x++) {
        uint32_t sum = (uint32_t)h0[x] + 4u * h1[x] + 6u * h2[x]
                     + 4u * h3[x] + h4[x];
        dst[x + 1] = (uint8_t)((sum + 128u) >> 8);
    }
    dst[0] = dst[1];
    dst[W + 1] = dst[W];
}

static void s_row_scalar(const uint8_t *restrict bp,
                         const uint8_t *restrict bc,
                         const uint8_t *restrict bn,
                         int32_t *restrict s, uint8_t *restrict d, int W) {
    for (int x = 0; x < W; x++) {
        int l  = bp[x]     + 2 * bc[x]     + bn[x];
        int r  = bp[x + 2] + 2 * bc[x + 2] + bn[x + 2];
        int gx = r - l;
        int t  = bp[x]     + 2 * bp[x + 1] + bp[x + 2];
        int bo = bn[x]     + 2 * bn[x + 1] + bn[x + 2];
        int gy = bo - t;
        s[x] = gx * gx + gy * gy;
        d[x] = dir_code(gx, gy);
    }
}

static void hist_row_scalar(const int32_t *restrict s, int W,
                            uint32_t (*restrict h)[256]) {
    for (int x = 0; x < W; x++) {
        int32_t v = s[x];
        int m = v > 65025 ? 255 : (int)sqrtf((float)v);
        h[x & (NHIST - 1)][m]++;
    }
}

#if DSH_AVX2
__attribute__((target("avx2")))
static void h_row_avx2(const uint8_t *restrict src,
                       uint16_t *restrict dst, int W) {
    if (W < 16) { h_row_scalar(src, dst, W); return; }
    dst[0] = (uint16_t)(11 * src[0] + 4 * src[1] + src[2]);
    dst[1] = (uint16_t)(5 * src[0] + 6 * src[1] + 4 * src[2] + src[3]);
    int x = 2;
    for (; x + 16 <= W - 2; x += 16) {
        __m256i s0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + x - 2)));
        __m256i s1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + x - 1)));
        __m256i s2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + x)));
        __m256i s3 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + x + 1)));
        __m256i s4 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + x + 2)));
        __m256i t = _mm256_add_epi16(s1, s3);
        __m256i sum = _mm256_add_epi16(_mm256_add_epi16(s0, s4),
                                       _mm256_slli_epi16(t, 2));
        sum = _mm256_add_epi16(sum, _mm256_add_epi16(_mm256_slli_epi16(s2, 2),
                                                   _mm256_slli_epi16(s2, 1)));
        _mm256_storeu_si256((__m256i *)(dst + x), sum);
    }
    for (; x < W - 2; x++)
        dst[x] = (uint16_t)(src[x-2] + 4 * src[x-1] + 6 * src[x]
                          + 4 * src[x+1] + src[x+2]);
    dst[W-2] = (uint16_t)(src[W-4] + 4 * src[W-3] + 6 * src[W-2] + 5 * src[W-1]);
    dst[W-1] = (uint16_t)(src[W-3] + 4 * src[W-2] + 11 * src[W-1]);
}

__attribute__((target("avx2")))
static void b_row_avx2(const uint16_t *restrict h0,
                       const uint16_t *restrict h1,
                       const uint16_t *restrict h2,
                       const uint16_t *restrict h3,
                       const uint16_t *restrict h4,
                       uint8_t *restrict dst, int W) {
    if (W < 16) { b_row_scalar(h0, h1, h2, h3, h4, dst, W); return; }
    int x = 0;
    const __m256i c128 = _mm256_set1_epi16(128);
    for (; x + 16 <= W; x += 16) {
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(h0 + x));
        __m256i a1 = _mm256_loadu_si256((const __m256i *)(h1 + x));
        __m256i a2 = _mm256_loadu_si256((const __m256i *)(h2 + x));
        __m256i a3 = _mm256_loadu_si256((const __m256i *)(h3 + x));
        __m256i a4 = _mm256_loadu_si256((const __m256i *)(h4 + x));
        __m256i t = _mm256_add_epi16(a1, a3);
        __m256i sum = _mm256_add_epi16(_mm256_add_epi16(a0, a4),
                                       _mm256_slli_epi16(t, 2));
        sum = _mm256_add_epi16(sum, _mm256_add_epi16(_mm256_slli_epi16(a2, 2),
                                                   _mm256_slli_epi16(a2, 1)));
        sum = _mm256_add_epi16(sum, c128);
        sum = _mm256_srli_epi16(sum, 8);
        __m256i p = _mm256_packus_epi16(sum, sum);
        p = _mm256_permute4x64_epi64(p, 0xD8);
        _mm_storeu_si128((__m128i *)(dst + 1 + x), _mm256_castsi256_si128(p));
    }
    for (; x < W; x++) {
        uint32_t sum = (uint32_t)h0[x] + 4u * h1[x] + 6u * h2[x]
                     + 4u * h3[x] + h4[x];
        dst[x + 1] = (uint8_t)((sum + 128u) >> 8);
    }
    dst[0] = dst[1];
    dst[W + 1] = dst[W];
}

__attribute__((target("avx2")))
static void s_row_avx2(const uint8_t *restrict bp,
                       const uint8_t *restrict bc,
                       const uint8_t *restrict bn,
                       int32_t *restrict s, uint8_t *restrict d, int W) {
    int x = 0;
    const __m256i v0 = _mm256_setzero_si256();
    const __m256i v1 = _mm256_set1_epi32(1);
    const __m256i v2 = _mm256_set1_epi32(2);
    const __m256i v3 = _mm256_set1_epi32(3);
    for (; x + 8 <= W; x += 8) {
        __m256i p0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(bp + x)));
        __m256i p1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(bp + x + 1)));
        __m256i p2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(bp + x + 2)));
        __m256i c0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(bc + x)));
        __m256i c1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(bc + x + 1)));
        __m256i c2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(bc + x + 2)));
        __m256i n0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(bn + x)));
        __m256i n1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(bn + x + 1)));
        __m256i n2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(bn + x + 2)));

        __m256i l = _mm256_add_epi32(p0, _mm256_add_epi32(_mm256_slli_epi32(c0, 1), n0));
        __m256i r = _mm256_add_epi32(p2, _mm256_add_epi32(_mm256_slli_epi32(c2, 1), n2));
        __m256i gx = _mm256_sub_epi32(r, l);
        __m256i top = _mm256_add_epi32(p0, _mm256_add_epi32(_mm256_slli_epi32(p1, 1), p2));
        __m256i bot = _mm256_add_epi32(n0, _mm256_add_epi32(_mm256_slli_epi32(n1, 1), n2));
        __m256i gy = _mm256_sub_epi32(bot, top);
        __m256i v = _mm256_add_epi32(_mm256_mullo_epi32(gx, gx),
                                     _mm256_mullo_epi32(gy, gy));
        _mm256_storeu_si256((__m256i *)(s + x), v);

        __m256i ax = _mm256_abs_epi32(gx);
        __m256i ay = _mm256_abs_epi32(gy);
        __m256i t0 = _mm256_sub_epi32(_mm256_add_epi32(_mm256_slli_epi32(ax, 2), ax),
                                      _mm256_add_epi32(_mm256_slli_epi32(ay, 3),
                                                       _mm256_slli_epi32(ay, 2)));
        __m256i c0m = _mm256_cmpgt_epi32(t0, _mm256_set1_epi32(-1));
        __m256i t1 = _mm256_sub_epi32(_mm256_add_epi32(_mm256_slli_epi32(ay, 2), ay),
                                      _mm256_add_epi32(_mm256_slli_epi32(ax, 3),
                                                       _mm256_slli_epi32(ax, 2)));
        __m256i c1m = _mm256_cmpgt_epi32(t1, _mm256_set1_epi32(-1));
        __m256i neg = _mm256_cmpgt_epi32(_mm256_setzero_si256(),
                                         _mm256_xor_si256(gx, gy));
        __m256i code = _mm256_blendv_epi8(v2, v3, neg);
        code = _mm256_blendv_epi8(code, v1, c1m);
        code = _mm256_blendv_epi8(code, v0, c0m);

        __m128i lo = _mm256_castsi256_si128(code);
        __m128i hi = _mm256_extracti128_si256(code, 1);
        __m128i p16 = _mm_packs_epi32(lo, hi);
        __m128i p8 = _mm_packus_epi16(p16, p16);
        _mm_storel_epi64((__m128i *)(d + x), p8);
    }
    if (x < W) s_row_scalar(bp + x, bc + x, bn + x, s + x, d + x, W - x);
}

__attribute__((target("avx2")))
static void hist_row_avx2(const int32_t *restrict s, int W,
                          uint32_t (*restrict h)[256]) {
    int x = 0;
    const __m256i c255 = _mm256_set1_epi32(255);
    for (; x + 8 <= W; x += 8) {
        __m256i vi = _mm256_loadu_si256((const __m256i *)(s + x));
        __m256 vf = _mm256_cvtepi32_ps(vi);
        __m256 sq = _mm256_sqrt_ps(vf);
        __m256i mi = _mm256_cvttps_epi32(sq);
        mi = _mm256_min_epi32(mi, c255);
        int m[8];
        _mm256_storeu_si256((__m256i *)m, mi);
        h[(x + 0) & (NHIST - 1)][m[0]]++;
        h[(x + 1) & (NHIST - 1)][m[1]]++;
        h[(x + 2) & (NHIST - 1)][m[2]]++;
        h[(x + 3) & (NHIST - 1)][m[3]]++;
        h[(x + 4) & (NHIST - 1)][m[4]]++;
        h[(x + 5) & (NHIST - 1)][m[5]]++;
        h[(x + 6) & (NHIST - 1)][m[6]]++;
        h[(x + 7) & (NHIST - 1)][m[7]]++;
    }
    if (x < W) hist_row_scalar(s + x, W - x, h);
}
#endif

static void h_row(const uint8_t *src, uint16_t *dst, int W) {
#if DSH_AVX2
    if (g_avx2) { h_row_avx2(src, dst, W); return; }
#endif
    h_row_scalar(src, dst, W);
}

static void b_row5(const uint16_t *h0, const uint16_t *h1, const uint16_t *h2,
                   const uint16_t *h3, const uint16_t *h4,
                   uint8_t *dst, int W) {
#if DSH_AVX2
    if (g_avx2) { b_row_avx2(h0, h1, h2, h3, h4, dst, W); return; }
#endif
    b_row_scalar(h0, h1, h2, h3, h4, dst, W);
}

static void ensure_h(Work *w, int target) {
    while (w->next_h <= target) {
        int sy = w->next_h++;
        const uint8_t *src = w->c->img + (size_t)sy * w->W;
        h_row(src, w->hbuf + (size_t)(sy & (NH - 1)) * w->W, w->W);
    }
}

static void b_row(Work *w, int yc) {
    const int W = w->W, H = w->H;
    int sm2 = cl(yc - 2, H - 1), sm1 = cl(yc - 1, H - 1);
    int sp1 = cl(yc + 1, H - 1), sp2 = cl(yc + 2, H - 1);
    ensure_h(w, sp2);
    const uint16_t *h0 = w->hbuf + (size_t)(sm2 & (NH - 1)) * W;
    const uint16_t *h1 = w->hbuf + (size_t)(sm1 & (NH - 1)) * W;
    const uint16_t *h2 = w->hbuf + (size_t)(yc  & (NH - 1)) * W;
    const uint16_t *h3 = w->hbuf + (size_t)(sp1 & (NH - 1)) * W;
    const uint16_t *h4 = w->hbuf + (size_t)(sp2 & (NH - 1)) * W;
    uint8_t *dst = w->bbuf + (size_t)(yc & (NB - 1)) * (W + 2);
    b_row5(h0, h1, h2, h3, h4, dst, W);
}

static void ensure_b(Work *w, int target) {
    while (w->next_b <= target)
        b_row(w, w->next_b++);
}

static void s_row(Work *w, int y, int do_hist) {
    const int W = w->W, H = w->H;
    int ym = cl(y - 1, H - 1), yp = cl(y + 1, H - 1);
    ensure_b(w, yp);
    const uint8_t *bp = w->bbuf + (size_t)(ym & (NB - 1)) * (W + 2);
    const uint8_t *bc = w->bbuf + (size_t)(y  & (NB - 1)) * (W + 2);
    const uint8_t *bn = w->bbuf + (size_t)(yp & (NB - 1)) * (W + 2);

    int32_t *restrict s = w->sbuf + (size_t)(y & (NS - 1)) * W;
    uint8_t *restrict d = w->dbuf + (size_t)(y & (NS - 1)) * W;

#if DSH_AVX2
    if (g_avx2) {
        s_row_avx2(bp, bc, bn, s, d, W);
        if (do_hist) hist_row_avx2(s, W, w->lhist);
        return;
    }
#endif
    s_row_scalar(bp, bc, bn, s, d, W);
    if (do_hist) hist_row_scalar(s, W, w->lhist);
}

static inline void nms_one(uint32_t *restrict row, int x,
                           const int32_t *restrict sp,
                           const int32_t *restrict sc,
                           const int32_t *restrict sn,
                           const uint8_t *restrict d) {
    int32_t v = sc[x];
    if (v < EDGE_T * EDGE_T) return;
    int k = d[x];
    const int offA[4] = {-1, 0, -1,  1};
    const int offB[4] = { 1, 0,  1, -1};
    const int32_t *rowA[4] = {sc, sp, sp, sp};
    const int32_t *rowB[4] = {sc, sn, sn, sn};
    if (v > rowA[k][x + offA[k]] && v >= rowB[k][x + offB[k]])
        row[x >> 5]++;
}

#if DSH_AVX2
__attribute__((target("avx2")))
static int nms_interior_avx2(int x, int W, uint32_t *restrict row,
                             const int32_t *restrict sp,
                             const int32_t *restrict sc,
                             const int32_t *restrict sn,
                             const uint8_t *restrict d) {
    const __m256i c4095 = _mm256_set1_epi32(EDGE_T * EDGE_T - 1);
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i k0c = _mm256_setzero_si256();
    const __m256i k1c = _mm256_set1_epi32(1);
    const __m256i k2c = _mm256_set1_epi32(2);
    const __m256i all = _mm256_set1_epi32(-1);
    for (; x + 8 <= W - 1; x += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(sc + x));
        __m256i cand = _mm256_cmpgt_epi32(v, c4095);
        if (!_mm256_movemask_ps(_mm256_castsi256_ps(cand))) continue;

        __m256i scL = _mm256_loadu_si256((const __m256i *)(sc + x - 1));
        __m256i scR = _mm256_loadu_si256((const __m256i *)(sc + x + 1));
        __m256i spC = _mm256_loadu_si256((const __m256i *)(sp + x));
        __m256i snC = _mm256_loadu_si256((const __m256i *)(sn + x));
        __m256i spL = _mm256_loadu_si256((const __m256i *)(sp + x - 1));
        __m256i snR = _mm256_loadu_si256((const __m256i *)(sn + x + 1));
        __m256i spR = _mm256_loadu_si256((const __m256i *)(sp + x + 1));
        __m256i snL = _mm256_loadu_si256((const __m256i *)(sn + x - 1));

        __m256i kk = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(d + x)));
        __m256i b0 = _mm256_cmpeq_epi32(kk, k0c);
        __m256i b1 = _mm256_cmpeq_epi32(kk, k1c);
        __m256i b2 = _mm256_cmpeq_epi32(kk, k2c);
        __m256i b3 = _mm256_andnot_si256(_mm256_or_si256(b0, _mm256_or_si256(b1, b2)), all);

        __m256i keep0 = _mm256_and_si256(_mm256_cmpgt_epi32(v, scL),
                                         _mm256_cmpgt_epi32(v, _mm256_sub_epi32(scR, one)));
        __m256i keep1 = _mm256_and_si256(_mm256_cmpgt_epi32(v, spC),
                                         _mm256_cmpgt_epi32(v, _mm256_sub_epi32(snC, one)));
        __m256i keep2 = _mm256_and_si256(_mm256_cmpgt_epi32(v, spL),
                                         _mm256_cmpgt_epi32(v, _mm256_sub_epi32(snR, one)));
        __m256i keep3 = _mm256_and_si256(_mm256_cmpgt_epi32(v, spR),
                                         _mm256_cmpgt_epi32(v, _mm256_sub_epi32(snL, one)));

        __m256i keep = _mm256_or_si256(
            _mm256_or_si256(_mm256_and_si256(keep0, b0), _mm256_and_si256(keep1, b1)),
            _mm256_or_si256(_mm256_and_si256(keep2, b2), _mm256_and_si256(keep3, b3)));
        keep = _mm256_and_si256(keep, cand);

        int m = _mm256_movemask_ps(_mm256_castsi256_ps(keep));
        row[x >> 5] += (uint32_t)__builtin_popcount((unsigned)m);
    }
    return x;
}
#endif

static void nms_row(int y, int W, int TW,
                    const int32_t *restrict sp,
                    const int32_t *restrict sc,
                    const int32_t *restrict sn,
                    const uint8_t *restrict d,
                    uint32_t *restrict ltiles) {
    const int32_t T = EDGE_T * EDGE_T;
    uint32_t *row = ltiles + (size_t)(y >> 5) * TW;

    if (W == 1) {
        int32_t v = sc[0];
        if (v >= T) {
            int32_t a = 0, b = 0;
            if (d[0] == 1) { a = sp[0]; b = sn[0]; }
            if (v > a && v >= b) row[0]++;
        }
        return;
    }

    {
        int32_t v = sc[0];
        if (v >= T) {
            int k = d[0];
            int32_t a, b;
            if (k == 0)      { a = 0;        b = sc[1]; }
            else if (k == 1) { a = sp[0];    b = sn[0]; }
            else if (k == 2) { a = 0;        b = sn[1]; }
            else             { a = sp[1];    b = 0; }
            if (v > a && v >= b) row[0]++;
        }
    }

    int x = 1;
#if DSH_AVX2
    if (g_avx2 && W >= 17) {
        for (; x < 8; x++) nms_one(row, x, sp, sc, sn, d);
        x = nms_interior_avx2(x, W, row, sp, sc, sn, d);
    }
#endif
    for (; x < W - 1; x++) nms_one(row, x, sp, sc, sn, d);

    {
        int32_t v = sc[W - 1];
        if (v >= T) {
            int k = d[W - 1];
            int32_t a, b;
            if (k == 0)      { a = sc[W - 2]; b = 0; }
            else if (k == 1) { a = sp[W - 1]; b = sn[W - 1]; }
            else if (k == 2) { a = sp[W - 2]; b = 0; }
            else             { a = 0;         b = sn[W - 2]; }
            if (v > a && v >= b) row[(W - 1) >> 5]++;
        }
    }
}

static void process_stripe(Ctx *c, Work *w, int y0, int y1) {
    const int W = c->W, H = c->H, TW = c->TW;
    w->next_h = cl(y0 - 4, H - 1);
    w->next_b = cl(y0 - 2, H - 1);

    const int32_t *sp;
    if (y0 > 0) {
        s_row(w, y0 - 1, 0);
        sp = w->sbuf + (size_t)((y0 - 1) & (NS - 1)) * W;
    } else {
        sp = w->zrow;
    }
    s_row(w, y0, 1);
    const int32_t *sc = w->sbuf + (size_t)(y0 & (NS - 1)) * W;

    for (int y = y0; y < y1; y++) {
        const int32_t *sn;
        if (y + 1 < H) {
            s_row(w, y + 1, (y + 1) < y1);
            sn = w->sbuf + (size_t)((y + 1) & (NS - 1)) * W;
        } else {
            sn = w->zrow;
        }
        const uint8_t *d = w->dbuf + (size_t)(y & (NS - 1)) * W;
        nms_row(y, W, TW, sp, sc, sn, d, w->ltiles);
        sp = sc;
        sc = sn;
    }
}

static void *worker(void *arg) {
    Work *w = (Work *)arg;
    const Ctx *c = w->c;
    const int W = c->W, H = c->H, TW = c->TW;

    w->W = W; w->H = H; w->TW = TW;
    w->hbuf  = (uint16_t *)malloc((size_t)NH * W * sizeof(uint16_t));
    w->bbuf  = (uint8_t  *)malloc((size_t)NB * (W + 2));
    w->sbuf  = (int32_t  *)malloc((size_t)NS * W * sizeof(int32_t));
    w->dbuf  = (uint8_t  *)malloc((size_t)NS * W);
    w->zrow  = (int32_t  *)malloc((size_t)W * sizeof(int32_t));
    if (!w->hbuf || !w->bbuf || !w->sbuf || !w->dbuf || !w->zrow)
        abort();
    memset(w->zrow, 0, (size_t)W * sizeof(int32_t));
    memset(w->lhist, 0, sizeof(w->lhist));

    for (;;) {
        int t = __atomic_fetch_add(&((Ctx *)c)->next, 1, __ATOMIC_RELAXED);
        if (t >= c->nstripes) break;
        int y0 = t * c->sh;
        int y1 = y0 + c->sh;
        if (y1 > H) y1 = H;
        if (y0 < H) process_stripe((Ctx *)c, w, y0, y1);
    }

    free(w->hbuf); free(w->bbuf); free(w->sbuf); free(w->dbuf);
    free(w->zrow);
    return NULL;
}

void run_kernel(const uint8_t *img, int W, int H,
                uint32_t hist[256], uint32_t *tiles) {
    const int TW = (W + TILE - 1) / TILE;
    const int TH = (H + TILE - 1) / TILE;
    const int ntile = TW * TH;

#if DSH_AVX2
#ifdef FORCE_SCALAR
    g_avx2 = 0;
#elif defined(FORCE_AVX2)
    g_avx2 = 1;
#else
    g_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
#endif
#endif

    memset(hist, 0, 256 * sizeof(uint32_t));
    memset(tiles, 0, (size_t)ntile * sizeof(uint32_t));

    Ctx c;
    c.img = img; c.W = W; c.H = H; c.TW = TW; c.TH = TH;
    c.next = 0;

    int target = NT * 4;
    int sh = (H + target - 1) / target;
    if (sh > BAND) sh = BAND;
    if (sh < 1) sh = 1;
    c.sh = sh;
    c.nstripes = (H + sh - 1) / sh;

    c.tiles = (uint32_t *)calloc((size_t)NT * ntile, sizeof(uint32_t));
    if (!c.tiles) abort();

    pthread_t th[NT];
    Work ws[NT];
    memset(ws, 0, sizeof(ws));
    for (int i = 0; i < NT; i++) {
        ws[i].c = &c;
        ws[i].ltiles = c.tiles + (size_t)i * ntile;
        pthread_create(&th[i], NULL, worker, &ws[i]);
    }
    for (int i = 0; i < NT; i++) pthread_join(th[i], NULL);

    for (int k = 0; k < 256; k++) {
        uint32_t v = 0;
        for (int i = 0; i < NT; i++)
            for (int j = 0; j < NHIST; j++)
                v += ws[i].lhist[j][k];
        hist[k] = v;
    }
    for (int i = 0; i < ntile; i++) {
        uint32_t v = 0;
        for (int k = 0; k < NT; k++) v += c.tiles[(size_t)k * ntile + i];
        tiles[i] = v;
    }

    free(c.tiles);
}