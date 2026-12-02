/* VOID ZERO — VOID MATRIX ENGINE v1: group-quantised matmul for real models.
 *
 * Y[T][M] = X[T][K] * W^T, W stored as F32, Q8G64 or Q4G64 (see tools/vz_import.py).
 * Quantised path: activations are quantised per 64-element block to int8 (scale sx = max|x|/127),
 * so  y = sum_c  s_rc * sx_tc * dot_int(u_rc, xq_tc)  +  sum_c  m_rc * sx_tc * sum(xq_tc)
 * where u are the unsigned weight codes, s/m the per-group scale/min (w = s*u + m).
 * The integer dot products use AVX-512 VNNI (vpdpbusd), the same instruction family measured in
 * the v0 kernels (mac4n). The block-wise activation scale keeps outlier channels local.
 */
#include "vz_llm.h"
#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/syscall.h>

static inline float h2f(uint16_t h) { return _cvtsh_ss(h); }
static size_t pad64(size_t n) { return (n + 63) & ~(size_t)63; }

int vz_tensor_from_blob(vz_tensor *t, int dtype, const uint8_t *blob, int M, int K) {
    t->dtype = dtype; t->M = M; t->K = K; t->w = blob; t->scale = t->mins = NULL; t->e8 = NULL;
    if (dtype == VZ_DT_F32) return 0;
    if (K % VZ_GROUP) return -1;
    if (dtype == VZ_DT_MXFP4) { t->e8 = blob + pad64((size_t)M * K / 2); return 0; }
    size_t nw = dtype == VZ_DT_Q4 ? (size_t)M * K / 2 : (size_t)M * K;
    size_t G = K / VZ_GROUP;
    t->scale = (const uint16_t *)(blob + pad64(nw));
    t->mins = (const uint16_t *)(blob + pad64(nw) + pad64((size_t)M * G * 2));
    return 0;
}

/* E2M1 code -> value (sign, 2 exponent bits, 1 mantissa bit): 0, 0.5, 1, 1.5, 2, 3, 4, 6 and negatives */
static const float vz_e2m1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

/* exact: e2m1 * 2^(e-127) is one rounding-free multiply by a power of two (ldexpf; subnormal results kept) */
static inline float mx_scale(uint8_t e) { return e == 255 ? NAN : ldexpf(1.f, (int)e - 127); }

void vz_dequant_row(const vz_tensor *W, int row, float *out) {
    const int K = W->K;
    if (W->dtype == VZ_DT_F32) { memcpy(out, (const float *)W->w + (size_t)row * K, sizeof(float) * K); return; }
    if (W->dtype == VZ_DT_MXFP4) {
        const uint8_t *p = W->w + (size_t)row * K / 2, *e = W->e8 + (size_t)row * (K / VZ_MX_BLOCK);
        for (int k = 0; k < K; k += 2) {
            const uint8_t e8 = e[k / VZ_MX_BLOCK];
            if (e8 == 255) { out[k] = out[k + 1] = NAN; continue; }
            out[k] = ldexpf(vz_e2m1[p[k / 2] & 15], (int)e8 - 127);
            out[k + 1] = ldexpf(vz_e2m1[p[k / 2] >> 4], (int)e8 - 127);
        }
        return;
    }
    const int G = K / VZ_GROUP;
    for (int c = 0; c < G; c++) {
        float s = h2f(W->scale[(size_t)row * G + c]), m = h2f(W->mins[(size_t)row * G + c]);
        float *o = out + 64 * c;
        if (W->dtype == VZ_DT_Q8) {
            const uint8_t *u = W->w + (size_t)row * K + 64 * c;
            for (int i = 0; i < 64; i++) o[i] = s * u[i] + m;
        } else {
            const uint8_t *p = W->w + (size_t)row * K / 2 + 32 * c;
            for (int i = 0; i < 32; i++) { o[i] = s * (p[i] & 15) + m; o[32 + i] = s * (p[i] >> 4) + m; }
        }
    }
}

/* FP32: each output is accumulated in 16 lanes over k (lane = k mod 16) and reduced with the same
 * horizontal sum, whether it comes from the register-blocked 4 rows x 4 tokens path (T >= 4) or from the
 * remainder path. Results are therefore bit-identical for any batch size T, which keeps batched
 * verification (Sweep-Verify) and prefill exactly consistent with token-by-token decoding. */
static inline float dot16(const float *w, const float *x, int K) {
    __m512 a = _mm512_setzero_ps();
    for (int k = 0; k < K; k += 16) a = _mm512_fmadd_ps(_mm512_loadu_ps(w + k), _mm512_loadu_ps(x + k), a);
    return _mm512_reduce_add_ps(a);
}

static void matmul_f32(const vz_tensor *W, const float *X, int T, float *Y) {
    const int M = W->M, K = W->K;
    const float *Wf = (const float *)W->w;
    if (K % 16) {                                   /* generic fallback (not used by supported models) */
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < M; r++)
            for (int t = 0; t < T; t++) {
                float s = 0.f;
                for (int k = 0; k < K; k++) s += Wf[(size_t)r * K + k] * X[(size_t)t * K + k];
                Y[(size_t)t * M + r] = s;
            }
        return;
    }
    const int T4 = T / 4 * 4, M4 = M / 4 * 4;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r += 4) {
        if (r < M4) {
            const float *w0 = Wf + (size_t)r * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
            for (int t = 0; t < T4; t += 4) {
                const float *x0 = X + (size_t)t * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K;
                __m512 a[4][4];
                for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) a[i][j] = _mm512_setzero_ps();
                for (int k = 0; k < K; k += 16) {
                    __m512 wv[4] = {_mm512_loadu_ps(w0 + k), _mm512_loadu_ps(w1 + k), _mm512_loadu_ps(w2 + k), _mm512_loadu_ps(w3 + k)};
                    __m512 xv[4] = {_mm512_loadu_ps(x0 + k), _mm512_loadu_ps(x1 + k), _mm512_loadu_ps(x2 + k), _mm512_loadu_ps(x3 + k)};
                    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) a[i][j] = _mm512_fmadd_ps(wv[i], xv[j], a[i][j]);
                }
                for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) Y[(size_t)(t + j) * M + r + i] = _mm512_reduce_add_ps(a[i][j]);
            }
            for (int t = T4; t < T; t++)
                for (int i = 0; i < 4; i++) Y[(size_t)t * M + r + i] = dot16(Wf + (size_t)(r + i) * K, X + (size_t)t * K, K);
        } else {
            for (int i = r; i < M; i++)
                for (int t = 0; t < T; t++) Y[(size_t)t * M + i] = dot16(Wf + (size_t)i * K, X + (size_t)t * K, K);
        }
    }
}

static void quant_act(const float *X, int T, int K, int8_t *xq, float *sx, float *xs) {
    const int G = K / VZ_GROUP;
    #pragma omp parallel for schedule(static) if (T * G > 256)
    for (int i = 0; i < T * G; i++) {
        const float *x = X + (size_t)i * VZ_GROUP;
        float mx = 0.f, sum = 0.f;
        for (int k = 0; k < VZ_GROUP; k++) { mx = fmaxf(mx, fabsf(x[k])); sum += x[k]; }
        float s = mx > 0 ? mx / 127.f : 1.f, inv = 1.f / s;
        int isum = 0;
        for (int k = 0; k < VZ_GROUP; k++) {
            int qv = (int)lrintf(x[k] * inv);
            xq[(size_t)i * VZ_GROUP + k] = (int8_t)qv;
            isum += qv;
        }
        (void)sum;
        sx[i] = mx > 0 ? s : 0.f;
        /* the zero-point/min term must use the SAME quantised activations as the integer dot,
         * otherwise the activation rounding error is multiplied by the (large) weight codes */
        xs[i] = sx[i] * (float)isum;
    }
}

static void matmul_q(const vz_tensor *W, const float *X, int T, float *Y) {
    const int M = W->M, K = W->K, G = K / VZ_GROUP;
    int8_t *xq = aligned_alloc(64, (size_t)T * K + 64);
    float *sx = malloc(sizeof(float) * T * G), *xs = malloc(sizeof(float) * T * G);
    quant_act(X, T, K, xq, sx, xs);
    const __m256i lowmask = _mm256_set1_epi8(0x0F);
    const int q4 = W->dtype == VZ_DT_Q4;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++) {
        const uint16_t *sr = W->scale + (size_t)r * G, *mr = W->mins + (size_t)r * G;
        for (int t0 = 0; t0 < T; t0 += 4) {
            const int tb = T - t0 < 4 ? T - t0 : 4;
            __m512 f0 = _mm512_setzero_ps(), f1 = f0, f2 = f0, f3 = f0;
            for (int c = 0; c < G; c++) {
                __m512i u;
                if (q4) {
                    __m256i v = _mm256_loadu_si256((const __m256i *)(W->w + (size_t)r * K / 2 + 32 * c));
                    u = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(v, lowmask)),
                                           _mm256_and_si256(_mm256_srli_epi16(v, 4), lowmask), 1);
                } else {
                    u = _mm512_loadu_si512(W->w + (size_t)r * K + 64 * c);
                }
                const float s = h2f(sr[c]);
                const int8_t *xb = xq + (size_t)t0 * K + 64 * c;
                const float *sxb = sx + (size_t)t0 * G + c;
#define VZ_ACC(J, F)                                                                          \
                F = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), u, \
                                    _mm512_loadu_si512(xb + (size_t)(J) * K))),               \
                                    _mm512_set1_ps(s * sxb[(size_t)(J) * G]), F);
                VZ_ACC(0, f0)
                if (tb > 1) { VZ_ACC(1, f1) }
                if (tb > 2) { VZ_ACC(2, f2) }
                if (tb > 3) { VZ_ACC(3, f3) }
#undef VZ_ACC
            }
            __m512 fs[4] = {f0, f1, f2, f3};
            for (int j = 0; j < tb; j++) {
                const float *xsb = xs + (size_t)(t0 + j) * G;
                float off = 0.f;
                for (int c = 0; c < G; c++) off += h2f(mr[c]) * xsb[c];
                Y[(size_t)(t0 + j) * M + r] = _mm512_reduce_add_ps(fs[j]) + off;
            }
        }
    }
    free(xq); free(sx); free(xs);
}


/* ------------------------------------------------------------------------------------------------------------
 * Phase 16: optional AMX-INT8 path for T >= 16 (VZ_AMX=1; default OFF).
 * One TDPBUSD per (16 weight rows, 16 tokens, one 64-group) gives the EXACT integer dot product of the group; the
 * float epilogue then adds  (float)dot * (s * sx)  group by group, and the same min/zero-point term as the reference.
 * Deterministic (independent of threads), but NOT bit-identical to the VNNI reference above, which accumulates 16
 * lane partial sums in float before reducing them: the rounding order differs (measured in docs/PHASE16). Exact Mode
 * therefore keeps the reference kernel; AMX is a separate, explicitly selected mode.
 * ------------------------------------------------------------------------------------------------------------ */
#if defined(__AMX_TILE__) && defined(__AMX_INT8__)
#define VZ_HAVE_AMX 1
typedef struct { uint8_t palette, start_row, rsv[14]; uint16_t colsb[16]; uint8_t rows[16]; } vz_tilecfg;
static int amx_state = -1;                         /* -1 unknown, 0 unavailable/off, 1 on */

static int amx_enabled(void) {
    if (amx_state >= 0) return amx_state;
    const char *e = getenv("VZ_AMX");
    if (!e || atoi(e) == 0) return amx_state = 0;
    /* ask the kernel for the AMX tile data state (ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) */
    amx_state = syscall(SYS_arch_prctl, 0x1023, 18) == 0;
    return amx_state;
}

static void amx_config(void) {
    vz_tilecfg c;
    memset(&c, 0, sizeof c);
    c.palette = 1;
    c.rows[0] = 16; c.colsb[0] = 64;              /* C: 16 rows x 16 int32 */
    c.rows[1] = 16; c.colsb[1] = 64;              /* A: 16 weight rows x 64 u8 codes (one group) */
    c.rows[2] = 16; c.colsb[2] = 64;              /* B: 16 (K/4) x (16 tokens x 4) s8, VNNI layout */
    _tile_loadconfig(&c);
}

static void matmul_q_amx(const vz_tensor *W, const float *X, int T, float *Y) {
    const int M = W->M, K = W->K, G = K / VZ_GROUP, TB = (T + 15) / 16;
    int8_t *xq = aligned_alloc(64, (size_t)T * K + 64);
    float *sx = malloc(sizeof(float) * T * G), *xs = malloc(sizeof(float) * T * G);
    quant_act(X, T, K, xq, sx, xs);
    /* activations in VNNI layout per (token block, group): B[kk][tt*4 + j] = xq[t0+tt][64c + 4kk + j] (zero padded) */
    int8_t *xb = aligned_alloc(64, (size_t)TB * G * 1024);
    float *sxp = calloc((size_t)TB * G * 16, sizeof(float));
    float *xsp = calloc((size_t)TB * G * 16, sizeof(float));      /* min-term activation sums, same layout */
    memset(xb, 0, (size_t)TB * G * 1024);
    for (int b = 0; b < TB; b++)
        for (int c = 0; c < G; c++) {
            int8_t *dst = xb + ((size_t)b * G + c) * 1024;
            for (int tt = 0; tt < 16 && b * 16 + tt < T; tt++) {
                const int8_t *src = xq + (size_t)(b * 16 + tt) * K + 64 * c;
                for (int kk = 0; kk < 16; kk++) memcpy(dst + kk * 64 + tt * 4, src + 4 * kk, 4);
                sxp[((size_t)b * G + c) * 16 + tt] = sx[(size_t)(b * 16 + tt) * G + c];
                xsp[((size_t)b * G + c) * 16 + tt] = xs[(size_t)(b * 16 + tt) * G + c];
            }
        }
    const int q4 = W->dtype == VZ_DT_Q4;
    #pragma omp parallel
    {
        amx_config();
        uint8_t *ab = aligned_alloc(64, (size_t)G * 1024);     /* 16 rows x K u8 codes, grouped [c][row][64] */
        int32_t cbuf[16][16] __attribute__((aligned(64)));
        #pragma omp for schedule(static)
        for (int r0 = 0; r0 < M; r0 += 16) {
            const int rn = M - r0 < 16 ? M - r0 : 16;
            memset(ab, 0, (size_t)G * 1024);
            for (int i = 0; i < rn; i++)
                for (int c = 0; c < G; c++) {
                    uint8_t *d = ab + (size_t)c * 1024 + i * 64;
                    if (q4) {
                        const uint8_t *p = W->w + (size_t)(r0 + i) * K / 2 + 32 * c;
                        for (int k = 0; k < 32; k++) { d[k] = p[k] & 15; d[32 + k] = p[k] >> 4; }
                    } else {
                        memcpy(d, W->w + (size_t)(r0 + i) * K + 64 * c, 64);
                    }
                }
            for (int b = 0; b < TB; b++) {
                __m512 acc[16];
                for (int i = 0; i < 16; i++) acc[i] = _mm512_setzero_ps();
                for (int c = 0; c < G; c++) {
                    _tile_zero(0);
                    _tile_loadd(1, ab + (size_t)c * 1024, 64);
                    _tile_loadd(2, xb + ((size_t)b * G + c) * 1024, 64);
                    _tile_dpbusd(0, 1, 2);
                    _tile_stored(0, cbuf, 64);
                    const __m512 sxv = _mm512_loadu_ps(sxp + ((size_t)b * G + c) * 16);
                    for (int i = 0; i < rn; i++) {
                        const float s = h2f(W->scale[(size_t)(r0 + i) * G + c]);
                        acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cbuf[i])), _mm512_mul_ps(_mm512_set1_ps(s), sxv), acc[i]);
                    }
                }
                for (int i = 0; i < rn; i++) {
                    /* min/zero-point term for 16 tokens at once (per output still summed over c in order) */
                    const uint16_t *mr = W->mins + (size_t)(r0 + i) * G;
                    __m512 off = _mm512_setzero_ps();
                    for (int c = 0; c < G; c++)
                        off = _mm512_fmadd_ps(_mm512_set1_ps(h2f(mr[c])), _mm512_loadu_ps(xsp + ((size_t)b * G + c) * 16), off);
                    float a[16];
                    _mm512_storeu_ps(a, _mm512_add_ps(acc[i], off));
                    for (int tt = 0; tt < 16 && b * 16 + tt < T; tt++) Y[(size_t)(b * 16 + tt) * M + r0 + i] = a[tt];
                }
            }
        }
        free(ab);
        _tile_release();
    }
    free(xq); free(sx); free(xs); free(xb); free(sxp); free(xsp);
}
#endif

int vz_amx_active(void) {
#ifdef VZ_HAVE_AMX
    return amx_enabled();
#else
    return 0;
#endif
}

/* Euclidean norm of each 64-element group of the activation AS THE KERNEL SEES IT: for quantised weights the
 * kernel multiplies by the int8-rounded activation x^ = rint(x/sx)*sx, so bounds must use ||x^_g||. */
void vz_act_group_norms(int dtype, const float *x, int K, float *out) {
    const int G = K / VZ_GROUP;
    for (int g = 0; g < G; g++) {
        const float *v = x + (size_t)g * VZ_GROUP;
        double s2 = 0;
        if (dtype == VZ_DT_F32 || dtype == VZ_DT_MXFP4) {   /* these kernels use the fp32 activation */
            for (int k = 0; k < VZ_GROUP; k++) s2 += (double)v[k] * v[k];
        } else {
            float mx = 0.f;
            for (int k = 0; k < VZ_GROUP; k++) mx = fmaxf(mx, fabsf(v[k]));
            if (mx > 0) {
                const float sc = mx / 127.f, inv = 1.f / sc;
                for (int k = 0; k < VZ_GROUP; k++) { const double q = (double)lrintf(v[k] * inv) * sc; s2 += q * q; }
            }
        }
        out[g] = (float)sqrt(s2);
    }
}

/* S3: MXFP4 x fp32 activations (no activation quantisation). Per 32-element block: even / odd elements are looked up
 * with one vpermps each from the E2M1 table, multiplied with the de-interleaved activations, the 16-lane block sum is
 * scaled by 2^(e-127) (exact, table) and accumulated in 4 x 16 float lanes (block index mod 4), then reduced. Each
 * weight block is decoded once for up to 4 tokens. The same operations in the same order for every (row, token), so
 * results do not depend on the batch size T. */
static void matmul_mxfp4(const vz_tensor *W, const float *X, int T, float *Y) {
    const int M = W->M, K = W->K, B = K / VZ_MX_BLOCK;
    float *xd = aligned_alloc(64, sizeof(float) * ((size_t)T * K + 16));   /* per block: 16 even, then 16 odd */
    for (int t = 0; t < T; t++)
        for (int b = 0; b < B; b++)
            for (int i = 0; i < 16; i++) {
                xd[(size_t)t * K + 32 * b + i] = X[(size_t)t * K + 32 * b + 2 * i];
                xd[(size_t)t * K + 32 * b + 16 + i] = X[(size_t)t * K + 32 * b + 2 * i + 1];
            }
    float sct[256];                                            /* E8M0 -> 2^(e-127), exact (sct[0] subnormal) */
    for (int e = 0; e < 256; e++) sct[e] = mx_scale((uint8_t)e);
    const __m512 lut = _mm512_loadu_ps(vz_e2m1);
    const __m512i m15 = _mm512_set1_epi32(15);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++) {
        const uint8_t *wr = W->w + (size_t)r * K / 2, *er = W->e8 + (size_t)r * B;
        for (int t0 = 0; t0 < T; t0 += 4) {                   /* decode each weight block once for up to 4 tokens */
            const int tb = T - t0 < 4 ? T - t0 : 4;
            __m512 acc[4][4];                                  /* [token][block mod 4]: 4 independent chains */
            for (int j = 0; j < 4; j++) for (int q = 0; q < 4; q++) acc[j][q] = _mm512_setzero_ps();
            for (int b = 0; b < B; b++) {
                const __m512i c = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(wr + 16 * b)));
                const __m512 we = _mm512_permutexvar_ps(_mm512_and_si512(c, m15), lut);
                const __m512 wo = _mm512_permutexvar_ps(_mm512_srli_epi32(c, 4), lut);
                const __m512 sc = _mm512_set1_ps(sct[er[b]]);
                for (int j = 0; j < tb; j++) {
                    const float *xt = xd + (size_t)(t0 + j) * K + 32 * b;
                    const __m512 s = _mm512_fmadd_ps(wo, _mm512_loadu_ps(xt + 16), _mm512_mul_ps(we, _mm512_loadu_ps(xt)));
                    acc[j][b & 3] = _mm512_fmadd_ps(s, sc, acc[j][b & 3]);
                }
            }
            for (int j = 0; j < tb; j++)
                Y[(size_t)(t0 + j) * M + r] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc[j][0], acc[j][1]),
                                                                                 _mm512_add_ps(acc[j][2], acc[j][3])));
        }
    }
    free(xd);
}

void vz_matmul(const vz_tensor *W, const float *X, int T, float *Y) {
    if (W->dtype == VZ_DT_F32) matmul_f32(W, X, T, Y);
    else if (W->dtype == VZ_DT_MXFP4) matmul_mxfp4(W, X, T, Y);
#ifdef VZ_HAVE_AMX
    else if (T >= 16 && amx_enabled()) matmul_q_amx(W, X, T, Y);
#endif
    else matmul_q(W, X, T, Y);
}

int vz_matmul_blob(int dtype, const uint8_t *blob, int M, int K, const float *X, int T, float *Y) {
    vz_tensor t;
    if (vz_tensor_from_blob(&t, dtype, blob, M, K)) return -1;
    vz_matmul(&t, X, T, Y);
    return 0;
}
