/* VOID ZERO — prototype kernels. See vz_kernels.h for the description.
 * Requires AVX-512 F/BW/VNNI/VBMI (checked at runtime by the callers). */
#include "vz_kernels.h"
#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

size_t vz_weight_bytes(int M, int K, int nb) { return (size_t)M * K * nb / 8; }

static void *xalloc(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 64)) abort();
    return p;
}

/* ---------------------------------------------------------------- packing */

void vz_lut_pack(const uint8_t *q, int M, int K, int nb, uint8_t *out) {
    const int T = M / 16, G = K / 16;
    memset(out, 0, vz_weight_bytes(M, K, nb));
    for (int t = 0; t < T; t++)
        for (int g = 0; g < G; g++)
            for (int b = 0; b < nb; b++) {
                uint8_t *dst = out + (((size_t)t * G + g) * nb + b) * 32;
                for (int r = 0; r < 16; r++)
                    for (int grp = 0; grp < 4; grp++) {
                        const uint8_t *src = q + (size_t)(16 * t + r) * K + 16 * g + 4 * grp;
                        int nib = 0;
                        for (int i = 0; i < 4; i++) nib |= ((src[i] >> b) & 1) << i;
                        int p = 4 * r + grp;
                        if (p < 32) dst[p] |= (uint8_t)nib;
                        else        dst[p - 32] |= (uint8_t)(nib << 4);
                    }
            }
}

static void mac_pack(const uint8_t *q, int M, int K, int nb, uint64_t *out) {
    const int C = K / 64;
    for (int r = 0; r < M; r++)
        for (int b = 0; b < nb; b++)
            for (int c = 0; c < C; c++) {
                uint64_t m = 0;
                for (int i = 0; i < 64; i++)
                    m |= (uint64_t)((q[(size_t)r * K + 64 * c + i] >> b) & 1) << i;
                out[((size_t)r * nb + b) * C + c] = m;
            }
}

void vz_matrix_init(vz_matrix *A, int M, int K, int nb, const uint8_t *q, const float *scale) {
    A->M = M; A->K = K; A->nb = nb;
    A->scale = xalloc(sizeof(float) * M);
    memcpy(A->scale, scale, sizeof(float) * M);
    A->mac_bits = xalloc(vz_weight_bytes(M, K, nb));
    A->lut_idx = xalloc(vz_weight_bytes(M, K, nb));
    mac_pack(q, M, K, nb, A->mac_bits);
    vz_lut_pack(q, M, K, nb, A->lut_idx);
}

void vz_matrix_free(vz_matrix *A) {
    free(A->scale); free(A->mac_bits); free(A->lut_idx);
    memset(A, 0, sizeof *A);
}

/* ---------------------------------------------------------- FP32 baseline */

void vz_f32_gemm(const float *W, int M, int K, const float *X, float *Y, int B) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++) {
        const float *w = W + (size_t)r * K;
        for (int j = 0; j < B; j++) {
            const float *x = X + (size_t)j * K;
            float s = 0.f;
            #pragma omp simd reduction(+:s)
            for (int k = 0; k < K; k++) s += w[k] * x[k];
            Y[(size_t)j * M + r] = s;
        }
    }
}

/* ------------------------------------------------------ helpers (per item) */

static float row_sum(const float *x, int K) {
    float s = 0.f;
    for (int k = 0; k < K; k++) s += x[k];
    return s;
}

/* ------------------------------------------------- MAC (VNNI) baseline path */

/* One weight row x BC activation vectors, NB bits, compile-time specialised so the
 * accumulators stay in registers. Two accumulator sets (even/odd 64-col chunk) break
 * the vpdpbusd dependency chain. Requires K % 128 == 0. */
#define MAC_ROW(NB, BC)                                                                  \
static void mac_row_##NB##_##BC(const uint64_t *bits, int C, const int8_t *xq, int K,    \
                                int32_t out[BC]) {                                       \
    __m512i acc[BC][2];                                                                  \
    for (int j = 0; j < BC; j++) acc[j][0] = acc[j][1] = _mm512_setzero_si512();         \
    for (int c = 0; c < C; c += 2)                                                       \
        for (int h = 0; h < 2; h++) {                                                    \
            __m512i xv[BC];                                                              \
            for (int j = 0; j < BC; j++)                                                 \
                xv[j] = _mm512_loadu_si512(xq + (size_t)j * K + 64 * (c + h));           \
            for (int b = 0; b < NB; b++) {                                               \
                __mmask64 m = _cvtu64_mask64(bits[(size_t)b * C + c + h]);               \
                __m512i w = _mm512_maskz_mov_epi8(m, _mm512_set1_epi8((char)(1 << b)));  \
                for (int j = 0; j < BC; j++) acc[j][h] = _mm512_dpbusd_epi32(acc[j][h], w, xv[j]); \
            }                                                                            \
        }                                                                                \
    for (int j = 0; j < BC; j++) out[j] = _mm512_reduce_add_epi32(_mm512_add_epi32(acc[j][0], acc[j][1])); \
}
MAC_ROW(1, 1) MAC_ROW(2, 1) MAC_ROW(3, 1) MAC_ROW(4, 1)
MAC_ROW(1, 4) MAC_ROW(2, 4) MAC_ROW(3, 4) MAC_ROW(4, 4)
typedef void (*mac_fn1)(const uint64_t *, int, const int8_t *, int, int32_t[1]);
typedef void (*mac_fn4)(const uint64_t *, int, const int8_t *, int, int32_t[4]);
static const mac_fn1 MAC1[5] = {0, mac_row_1_1, mac_row_2_1, mac_row_3_1, mac_row_4_1};
static const mac_fn4 MAC4[5] = {0, mac_row_1_4, mac_row_2_4, mac_row_3_4, mac_row_4_4};

void vz_mac_gemm(const vz_matrix *A, const float *X, float *Y, int B) {
    const int M = A->M, K = A->K, nb = A->nb, C = K / 64;
    const float c0 = (float)((1 << nb) - 1) * 0.5f;
    int8_t *xq = xalloc((size_t)B * K);
    float *sx = xalloc(sizeof(float) * B), *sum = xalloc(sizeof(float) * B);
    for (int j = 0; j < B; j++) {
        const float *x = X + (size_t)j * K;
        float mx = 1e-30f;
        for (int k = 0; k < K; k++) mx = fmaxf(mx, fabsf(x[k]));
        sx[j] = mx / 127.f;
        for (int k = 0; k < K; k++) xq[(size_t)j * K + k] = (int8_t)lrintf(x[k] / sx[j]);
        sum[j] = row_sum(x, K);
    }
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++) {
        const uint64_t *bits = A->mac_bits + (size_t)r * nb * C;
        int32_t out[4];
        int j0 = 0;
        for (; j0 + 4 <= B; j0 += 4) {
            MAC4[nb](bits, C, xq + (size_t)j0 * K, K, out);
            for (int j = 0; j < 4; j++)
                Y[(size_t)(j0 + j) * M + r] = A->scale[r] * ((float)out[j] * sx[j0 + j] - c0 * sum[j0 + j]);
        }
        for (; j0 < B; j0++) {
            MAC1[nb](bits, C, xq + (size_t)j0 * K, K, out);
            Y[(size_t)j0 * M + r] = A->scale[r] * ((float)out[0] * sx[j0] - c0 * sum[j0]);
        }
    }
    free(xq); free(sx); free(sum);
}

void vz_mac4n_pack(const uint8_t *q, int M, int K, uint8_t *out) {
    for (int r = 0; r < M; r++)
        for (int c = 0; c < K / 64; c++)
            for (int i = 0; i < 32; i++) {
                const uint8_t *src = q + (size_t)r * K + 64 * c;
                out[(size_t)r * K / 2 + 32 * c + i] = (uint8_t)(src[i] | (src[32 + i] << 4));
            }
}

void vz_mac4n_gemm(const uint8_t *packed, const float *scale, int M, int K,
                   const float *X, float *Y, int B) {
    const int C = K / 64;
    const float c0 = 7.5f;
    int8_t *xq = xalloc((size_t)B * K);
    float *sx = xalloc(sizeof(float) * B), *sum = xalloc(sizeof(float) * B);
    for (int j = 0; j < B; j++) {
        const float *x = X + (size_t)j * K;
        float mx = 1e-30f;
        for (int k = 0; k < K; k++) mx = fmaxf(mx, fabsf(x[k]));
        sx[j] = mx / 127.f;
        for (int k = 0; k < K; k++) xq[(size_t)j * K + k] = (int8_t)lrintf(x[k] / sx[j]);
        sum[j] = row_sum(x, K);
    }
    const __m256i lowmask = _mm256_set1_epi8(0x0F);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++) {
        const uint8_t *w = packed + (size_t)r * K / 2;
        for (int j0 = 0; j0 < B; j0 += 4) {
            const int bc = B - j0 < 4 ? B - j0 : 4;
            __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
            for (int c = 0; c < C; c += 2) {
                __m256i v0 = _mm256_loadu_si256((const __m256i *)(w + 32 * c));
                __m256i v1 = _mm256_loadu_si256((const __m256i *)(w + 32 * c + 32));
                __m512i u0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(v0, lowmask)),
                                                _mm256_and_si256(_mm256_srli_epi16(v0, 4), lowmask), 1);
                __m512i u1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(v1, lowmask)),
                                                _mm256_and_si256(_mm256_srli_epi16(v1, 4), lowmask), 1);
                const int8_t *x0 = xq + (size_t)j0 * K + 64 * c;
                a0 = _mm512_dpbusd_epi32(a0, u0, _mm512_loadu_si512(x0));
                b0 = _mm512_dpbusd_epi32(b0, u1, _mm512_loadu_si512(x0 + 64));
                if (bc > 1) { a1 = _mm512_dpbusd_epi32(a1, u0, _mm512_loadu_si512(x0 + K));
                              b1 = _mm512_dpbusd_epi32(b1, u1, _mm512_loadu_si512(x0 + K + 64)); }
                if (bc > 2) { a2 = _mm512_dpbusd_epi32(a2, u0, _mm512_loadu_si512(x0 + 2 * K));
                              b2 = _mm512_dpbusd_epi32(b2, u1, _mm512_loadu_si512(x0 + 2 * K + 64)); }
                if (bc > 3) { a3 = _mm512_dpbusd_epi32(a3, u0, _mm512_loadu_si512(x0 + 3 * K));
                              b3 = _mm512_dpbusd_epi32(b3, u1, _mm512_loadu_si512(x0 + 3 * K + 64)); }
            }
            __m512i acc[4] = {_mm512_add_epi32(a0, b0), _mm512_add_epi32(a1, b1),
                              _mm512_add_epi32(a2, b2), _mm512_add_epi32(a3, b3)};
            for (int j = 0; j < bc; j++)
                Y[(size_t)(j0 + j) * M + r] =
                    scale[r] * ((float)_mm512_reduce_add_epi32(acc[j]) * sx[j0 + j] - c0 * sum[j0 + j]);
        }
    }
    free(xq); free(sx); free(sum);
}

/* ------------------------------------------------------- LUT (lookup) path */

/* Build int8 lookup tables for one activation vector.
 * tbl layout: for quad-group g (16 cols) 64 bytes: byte 16*grp + m = sum_{i: bit i of m} x[16g+4grp+i]
 * Returns the table scale (float value = int8 * scale). */
static float build_tables(const float *x, int K, int8_t *tbl, float *ftmp) {
    const int NG = K / 4;
    float mx = 1e-30f;
    for (int g = 0; g < NG; g++) {
        const float *xs = x + 4 * g;
        float *t = ftmp + 16 * g;
        t[0] = 0.f;
        for (int m = 1; m < 16; m++) {
            int low = m & -m, i = __builtin_ctz(m);   /* t[m] = t[m without lowest bit] + x[i] */
            t[m] = t[m ^ low] + xs[i];
            float a = fabsf(t[m]);
            if (a > mx) mx = a;
        }
    }
    const float st = mx / 127.f, inv = 1.f / st;
    for (int g = 0; g < NG * 16; g++) tbl[g] = (int8_t)lrintf(ftmp[g] * inv);
    return st;
}

/* BC = batch items processed together (compile-time), NB = bits (compile-time) */
#define LUT_TILE(NB, BC)                                                                 \
static void lut_tile_##NB##_##BC(const uint8_t *idx_base, int G, const int8_t *const *tbls, \
                                 int32_t out[BC][16]) {                                  \
    const __m512i ones = _mm512_set1_epi8(1);                                            \
    const __m256i lowmask = _mm256_set1_epi8(0x0F);                                      \
    /* byte p of the index vector belongs to group (p % 4) -> table offset 16*(p%4) */   \
    const __m512i offs = _mm512_set1_epi32(0x30201000);                                  \
    __m512i acc[BC][NB];                                                                 \
    for (int j = 0; j < BC; j++) for (int b = 0; b < NB; b++) acc[j][b] = _mm512_setzero_si512(); \
    for (int g = 0; g < G; g++) {                                                        \
        __m512i idx[NB];                                                                 \
        const uint8_t *p = idx_base + (size_t)g * NB * 32;                               \
        for (int b = 0; b < NB; b++) {                                                   \
            __m256i v = _mm256_loadu_si256((const __m256i *)(p + 32 * b));               \
            __m256i lo = _mm256_and_si256(v, lowmask);                                   \
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), lowmask);             \
            idx[b] = _mm512_or_si512(_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), offs); \
        }                                                                                \
        for (int j = 0; j < BC; j++) {                                                   \
            __m512i t = _mm512_loadu_si512(tbls[j] + 64 * g);                            \
            for (int b = 0; b < NB; b++)                                                 \
                acc[j][b] = _mm512_dpbusd_epi32(acc[j][b], ones,                         \
                                                _mm512_permutexvar_epi8(idx[b], t));     \
        }                                                                                \
    }                                                                                    \
    for (int j = 0; j < BC; j++) {                                                       \
        __m512i s = _mm512_setzero_si512();                                              \
        for (int b = 0; b < NB; b++) s = _mm512_add_epi32(s, _mm512_slli_epi32(acc[j][b], b)); \
        _mm512_storeu_si512(out[j], s);                                                  \
    }                                                                                    \
}

LUT_TILE(1, 1) LUT_TILE(2, 1) LUT_TILE(3, 1) LUT_TILE(4, 1)
LUT_TILE(1, 4) LUT_TILE(2, 4) LUT_TILE(3, 4) LUT_TILE(4, 4)

typedef void (*lut_tile_fn1)(const uint8_t *, int, const int8_t *const *, int32_t[1][16]);
typedef void (*lut_tile_fn4)(const uint8_t *, int, const int8_t *const *, int32_t[4][16]);
static const lut_tile_fn1 TILE1[5] = {0, lut_tile_1_1, lut_tile_2_1, lut_tile_3_1, lut_tile_4_1};
static const lut_tile_fn4 TILE4[5] = {0, lut_tile_1_4, lut_tile_2_4, lut_tile_3_4, lut_tile_4_4};

void vz_lut_gemm_raw(const uint8_t *lut_idx, const float *scale, int M, int K, int nb,
                     const float *X, float *Y, int B) {
    const int T = M / 16, G = K / 16;
    const float c0 = (float)((1 << nb) - 1) * 0.5f;
    int8_t *tbl = xalloc((size_t)B * K * 4);
    float *st = xalloc(sizeof(float) * B), *sum = xalloc(sizeof(float) * B);
    float *ftmp = xalloc(sizeof(float) * K * 4);
    for (int j = 0; j < B; j++) {
        st[j] = build_tables(X + (size_t)j * K, K, tbl + (size_t)j * K * 4, ftmp);
        sum[j] = row_sum(X + (size_t)j * K, K);
    }
    free(ftmp);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        const uint8_t *base = lut_idx + (size_t)t * G * nb * 32;
        int32_t out[4][16];
        int j0 = 0;
        for (; j0 + 4 <= B; j0 += 4) {
            const int8_t *tp[4] = {tbl + (size_t)j0 * K * 4, tbl + (size_t)(j0 + 1) * K * 4,
                                   tbl + (size_t)(j0 + 2) * K * 4, tbl + (size_t)(j0 + 3) * K * 4};
            TILE4[nb](base, G, tp, out);
            for (int j = 0; j < 4; j++)
                for (int r = 0; r < 16; r++) {
                    int row = 16 * t + r;
                    Y[(size_t)(j0 + j) * M + row] =
                        scale[row] * ((float)out[j][r] * st[j0 + j] - c0 * sum[j0 + j]);
                }
        }
        for (; j0 < B; j0++) {
            const int8_t *tp[1] = {tbl + (size_t)j0 * K * 4};
            TILE1[nb](base, G, tp, (int32_t(*)[16])out);
            for (int r = 0; r < 16; r++) {
                int row = 16 * t + r;
                Y[(size_t)j0 * M + row] = scale[row] * ((float)out[0][r] * st[j0] - c0 * sum[j0]);
            }
        }
    }
    free(tbl); free(st); free(sum);
}
