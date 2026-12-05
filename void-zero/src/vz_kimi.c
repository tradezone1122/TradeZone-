/* VOID ZERO — Kimi K3.1 operations missing from VZX v2 (S5 follow-up). CPU reference kernels, single precision.
 *
 * Every definition below was taken from a PUBLIC, VERSIONED source (not guessed):
 *   vLLM commit 9ec9eff2113e0abaf37fa2a5f8df1223d4e3114f (github.com/vllm-project/vllm):
 *     vllm/model_executor/layers/activation.py            SituAndMul            -> vz_k_situ_mul
 *     vllm/models/kimi_k3/nvidia/ops/attn_res.py           _attn_res_kernel      -> vz_k_attn_res
 *     vllm/models/kimi_k3/nvidia/model.py                  KimiDecoderLayer      (where AttnRes is applied)
 *     vllm/models/kimi_k3/nvidia/kda.py + ops/kda_conv.py  KDA layer             -> vz_k_conv, vz_k_gate
 *     vllm/third_party/flash_linear_attention/ops/kda.py   kda_gate_fwd_kernel, layer_norm_gated (sigmoid)
 *                                                                                -> vz_k_gate, vz_k_rmsnorm_gated
 *     vllm/third_party/flash_linear_attention/ops/fused_recurrent.py   q/k L2 norm (eps 1e-6), q * scale
 *                                                                                -> vz_k_l2norm (+ src/vz_ops2.c vz_linattn)
 *     vllm/models/kimi_k3/nvidia/dsa.py                    DSA indexer (layernorm k, weights * hd^-0.5 * H^-0.5)
 *                                                                                -> vz_k_layernorm, vz_mla_sparse
 *   moonshotai/Kimi-K3.1-Pro config.json: hidden_act "situ", activation_situ_beta 4.0, activation_situ_linear_beta 25.0,
 *     attn_res_block_size 12, gate_lower_bound -5.0, short_conv_kernel_size 4, index_k_norm_type "layernorm".
 * These kernels reproduce the MATHEMATICAL definitions in fp32 / double; the vLLM GPU kernels compute in bf16 / fp32
 * with other summation orders, so results are not bit-identical to vLLM. Tests: tests/test_kimi_ops.py (independent
 * float64 numpy formulations). Nothing here runs the Kimi model (no checkpoint is available in this environment).
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline float sigm(float x) { return 1.f / (1.f + expf(-x)); }

/* situ GLU: out = beta * tanh(g / beta) * sigmoid(g) * (lbeta > 0 ? lbeta * tanh(u / lbeta) : u)   (n elements) */
int vz_k_situ_mul(int n, const float *g, const float *u, float beta, float lbeta, float *out) {
    if (n < 0 || !(beta > 0.f)) return -1;
    for (int i = 0; i < n; i++) {
        const float a = beta * tanhf(g[i] / beta) * sigm(g[i]);
        const float b = lbeta > 0.f ? lbeta * tanhf(u[i] / lbeta) : u[i];
        out[i] = a * b;
    }
    return 0;
}

/* KDA short convolution: causal depthwise conv of width W over C channels, then SiLU.
 * y[t][c] = silu( sum_{j<W} w[c][j] * x'[t - (W-1) + j][c] ), x' = rolling state (the W-1 previous inputs) followed by x.
 * state[c][W-1] (oldest first) is read and updated (decode = T 1, prefill = T > 1, both from the same state). */
int vz_k_conv(int T, int C, int W, const float *x, const float *w, float *state, float *out) {
    if (T < 0 || C <= 0 || W <= 0) return -1;
    const int S = W - 1;
    float *win = malloc(sizeof(float) * (size_t)W);
    if (!win) return -2;
    for (int c = 0; c < C; c++) {
        float *st = state + (size_t)c * (S > 0 ? S : 1);
        for (int t = 0; t < T; t++) {
            for (int j = 0; j < S; j++) win[j] = st[j];
            win[S] = x[(size_t)t * C + c];
            float a = 0.f;
            for (int j = 0; j < W; j++) a += w[(size_t)c * W + j] * win[j];
            out[(size_t)t * C + c] = a * sigm(a);
            for (int j = 0; j < S; j++) st[j] = win[j + 1];
        }
    }
    free(win);
    return 0;
}

/* KDA gate (log decay per key channel), H heads of D channels, T tokens:
 *   lower_bound < 0 : g = lower_bound * sigmoid(exp(A_log[h]) * (gin + dt_bias))      (Kimi K3.1: -5.0)
 *   otherwise       : g = -exp(A_log[h]) * softplus(gin + dt_bias), softplus(z) = z if z > 20 else log(1 + exp(z)) */
int vz_k_gate(int T, int H, int D, const float *gin, const float *A_log, const float *dt_bias, float lower_bound,
              float *g) {
    if (T < 0 || H <= 0 || D <= 0) return -1;
    for (int t = 0; t < T; t++)
        for (int h = 0; h < H; h++) {
            const float a = expf(A_log[h]);
            for (int i = 0; i < D; i++) {
                const size_t o = (size_t)t * H * D + (size_t)h * D + i;
                const float z = gin[o] + (dt_bias ? dt_bias[(size_t)h * D + i] : 0.f);
                g[o] = lower_bound < 0.f ? lower_bound * sigm(a * z) : -a * (z > 20.f ? z : log1pf(expf(z)));
            }
        }
    return 0;
}

/* per-head L2 normalisation in place: x_h /= sqrt(sum x_h^2 + eps)   (FLA: eps 1e-6) */
int vz_k_l2norm(int T, int H, int D, float *x, float eps) {
    if (T < 0 || H <= 0 || D <= 0) return -1;
    for (size_t r = 0; r < (size_t)T * H; r++) {
        float *v = x + r * D;
        double s = 0;
        for (int i = 0; i < D; i++) s += (double)v[i] * v[i];
        const float inv = (float)(1.0 / sqrt(s + eps));
        for (int i = 0; i < D; i++) v[i] *= inv;
    }
    return 0;
}

/* gated RMSNorm per head (KDA o_norm, activation "sigmoid"): y = x / sqrt(mean(x^2) + eps) * w * sigmoid(g) */
int vz_k_rmsnorm_gated(int T, int H, int D, const float *x, const float *gt, const float *w, float eps, float *y) {
    if (T < 0 || H <= 0 || D <= 0) return -1;
    for (size_t r = 0; r < (size_t)T * H; r++) {
        const float *v = x + r * D, *g = gt + r * D;
        double s = 0;
        for (int i = 0; i < D; i++) s += (double)v[i] * v[i];
        const float inv = (float)(1.0 / sqrt(s / D + eps));
        for (int i = 0; i < D; i++) y[r * D + i] = v[i] * inv * w[i] * sigm(g[i]);
    }
    return 0;
}

/* LayerNorm with weight and bias over n (the DSA indexer key norm, index_k_norm_type "layernorm") */
int vz_k_layernorm(int T, int n, const float *x, const float *w, const float *b, float eps, float *y) {
    if (T < 0 || n <= 0) return -1;
    for (int t = 0; t < T; t++) {
        const float *v = x + (size_t)t * n;
        double mu = 0, var = 0;
        for (int i = 0; i < n; i++) mu += v[i];
        mu /= n;
        for (int i = 0; i < n; i++) { const double d = v[i] - mu; var += d * d; }
        const float inv = (float)(1.0 / sqrt(var / n + eps)), m = (float)mu;
        for (int i = 0; i < n; i++) y[(size_t)t * n + i] = (v[i] - m) * inv * w[i] + (b ? b[i] : 0.f);
    }
    return 0;
}

/* Block Attention Residual (one call = one AttnRes point of a decoder layer), per token t:
 *   if delta:            prefix += delta
 *   if write_idx >= 0:   blocks[write_idx] = prefix
 *   sources i = blocks[0 .. nblk-1], then prefix;   logit_i = (v_i . (norm_w * qk_w)) / sqrt(mean(v_i^2) + eps)
 *   mixed = sum_i softmax(logit)_i v_i;   out = out_w ? mixed / sqrt(mean(mixed^2) + out_eps) * out_w : mixed
 * prefix [T][d], delta [T][d] or NULL, blocks [T][maxblk][d]. */
int vz_k_attn_res(int T, int d, int maxblk, float *prefix, const float *delta, float *blocks, int nblk, int write_idx,
                  const float *norm_w, const float *qk_w, const float *out_w, float eps, float out_eps, float *out) {
    if (T < 0 || d <= 0 || nblk < 0 || nblk > maxblk || write_idx >= maxblk) return -1;
    float *lg = malloc(sizeof(float) * (size_t)(nblk + 1));
    double *mx = malloc(sizeof(double) * (size_t)d);
    if (!lg || !mx) { free(lg); free(mx); return -2; }
    for (int t = 0; t < T; t++) {
        float *P = prefix + (size_t)t * d, *B = blocks + (size_t)t * maxblk * d;
        if (delta) for (int i = 0; i < d; i++) P[i] += delta[(size_t)t * d + i];
        if (write_idx >= 0) memcpy(B + (size_t)write_idx * d, P, sizeof(float) * d);
        float m = -INFINITY;
        for (int s = 0; s <= nblk; s++) {
            const float *v = s < nblk ? B + (size_t)s * d : P;
            double ss = 0, dot = 0;
            for (int i = 0; i < d; i++) { ss += (double)v[i] * v[i]; dot += (double)v[i] * norm_w[i] * qk_w[i]; }
            lg[s] = (float)(dot / sqrt(ss / d + eps));
            if (lg[s] > m) m = lg[s];
        }
        double den = 0;
        for (int s = 0; s <= nblk; s++) { lg[s] = expf(lg[s] - m); den += lg[s]; }
        for (int i = 0; i < d; i++) mx[i] = 0;
        for (int s = 0; s <= nblk; s++) {
            const float *v = s < nblk ? B + (size_t)s * d : P;
            for (int i = 0; i < d; i++) mx[i] += (double)lg[s] * v[i];
        }
        float *o = out + (size_t)t * d;
        double ss = 0;
        for (int i = 0; i < d; i++) { o[i] = (float)(mx[i] / den); ss += (double)o[i] * o[i]; }
        if (out_w) {
            const float inv = (float)(1.0 / sqrt(ss / d + out_eps));
            for (int i = 0; i < d; i++) o[i] = o[i] * inv * out_w[i];
        }
    }
    free(lg); free(mx);
    return 0;
}

/* DSA over the MLA LATENT cache: absorbed MLA attention (src/vz_ops2.c vz_mla, same arithmetic) restricted to the
 * positions selected by the indexer (vz_dsa_select: sel [T][topk] ascending, -1 padded, nsel [T]). With every
 * position selected the result equals vz_mla bit for bit (same order of operations). */
int vz_mla_sparse(int H, int dn, int dr, int dv, int r, const float *q, const float *c, const float *kr,
                  const float *Wuk, const float *Wuv, const int32_t *sel, const int32_t *nsel, int topk, int pos, int T,
                  float scale, float *out) {
    if (H <= 0 || dn <= 0 || dr < 0 || dv <= 0 || r <= 0 || T < 0 || pos < 0 || topk <= 0) return -1;
    const int qd = dn + dr;
    float *ql = malloc(sizeof(float) * r), *ctx = malloc(sizeof(float) * r), *sc = malloc(sizeof(float) * topk);
    if (!ql || !ctx || !sc) { free(ql); free(ctx); free(sc); return -2; }
    for (int t = 0; t < T; t++) {
        const int32_t *st = sel + (size_t)t * topk;
        const int ns = nsel[t];
        if (ns <= 0 || ns > topk) { free(ql); free(ctx); free(sc); return -3; }
        for (int m = 0; m < ns; m++)
            if (st[m] < 0 || st[m] > pos + t || (m && st[m] <= st[m - 1])) { free(ql); free(ctx); free(sc); return -4; }
        for (int h = 0; h < H; h++) {
            const float *qn = q + (size_t)t * H * qd + (size_t)h * qd, *qr = qn + dn;
            for (int a = 0; a < r; a++) {
                float s = 0.f;
                for (int i = 0; i < dn; i++) s += Wuk[((size_t)h * dn + i) * r + a] * qn[i];
                ql[a] = s;
            }
            float mx = -INFINITY;
            for (int m = 0; m < ns; m++) {
                const int j = st[m];
                float s = 0.f;
                for (int a = 0; a < r; a++) s += ql[a] * c[(size_t)j * r + a];
                for (int i = 0; i < dr; i++) s += qr[i] * kr[(size_t)j * dr + i];
                sc[m] = s * scale;
                if (sc[m] > mx) mx = sc[m];
            }
            double sum = 0;
            for (int m = 0; m < ns; m++) { sc[m] = expf(sc[m] - mx); sum += sc[m]; }
            const float inv = (float)(1.0 / sum);
            for (int a = 0; a < r; a++) ctx[a] = 0.f;
            for (int m = 0; m < ns; m++) {
                const float pj = sc[m] * inv;
                for (int a = 0; a < r; a++) ctx[a] += pj * c[(size_t)st[m] * r + a];
            }
            float *o = out + (size_t)t * H * dv + (size_t)h * dv;
            for (int i = 0; i < dv; i++) {
                float s = 0.f;
                for (int a = 0; a < r; a++) s += Wuv[((size_t)h * dv + i) * r + a] * ctx[a];
                o[i] = s;
            }
        }
    }
    free(ql); free(ctx); free(sc);
    return 0;
}

/* ---------------------------------------------------------------------------------------------------------------
 * SPEED-B1 (Kimi bytes per token): BF16 checkpoint matrices -> VOID Q8G64 / Q4G64 (the VZM layouts read by vz_matmul
 * and by the engine QMV unit), done once when the model is copied to the external SSD, so that every decode token reads
 * 8.5 or 4.5 bits per weight instead of 16. Rows are independent (OpenMP). Scales / mins are rounded to f16 BEFORE the
 * codes are chosen, so the stored (code, s16, m16) triple is exactly what the kernels dequantise.
 *   w        BF16 bits [M][K] (K % 64 == 0)
 *   Q4G64:   codes [M][K/2] (group g, element j < 32 in the low nibble of byte g*32+j, element j+32 in the high nibble),
 *            w ~= q * s + m, q in 0..15; candidate ranges = min-max shrunk by 1, .95, .9, .85, .8, each refined by
 *            4 alternating least-squares steps (as tools/vz_import.py _q4_fit); the candidate with the lowest squared error per group is kept.
 *   Q8G64:   codes [M][K] = q + 128, q = rint(w / s) in -127..127, s = absmax / 127, m = -128 s (as tools/vz_import.py).
 * Returns 0, or -1 on bad arguments. err2 (optional) receives sum of squared weight error and sum of squared weights. */
static inline float h16r(float x) { return (float)(_Float16)x; }
static inline uint16_t h16b(float x) { _Float16 h = (_Float16)x; uint16_t u; memcpy(&u, &h, 2); return u; }
static inline float bf2f(uint16_t u) { uint32_t v = (uint32_t)u << 16; float f; memcpy(&f, &v, 4); return f; }

static double q4_group(const float *x, float *s_out, float *m_out, uint8_t *q_out) {
    float mn = x[0], mx = x[0];
    for (int j = 1; j < 64; j++) { mn = x[j] < mn ? x[j] : mn; mx = x[j] > mx ? x[j] : mx; }
    static const float shr[5] = {1.f, .95f, .9f, .85f, .8f};
    double best = -1;
    uint8_t q[64];
    *s_out = 0.f; *m_out = 0.f; memset(q_out, 0, 64);
    for (int c = 0; c < 5; c++) {
        float h = (mx - mn) * 0.5f * shr[c], ctr = (mx + mn) * 0.5f;
        float s = 2.f * h / 15.f, m = ctr - h;
        for (int it = 0; it < 4; it++) {                        /* 4 alternating least-squares steps (as _q4_fit) */
            for (int j = 0; j < 64; j++) {
                float v = s > 0.f ? rintf((x[j] - m) / s) : 0.f;
                q[j] = (uint8_t)(v < 0.f ? 0.f : v > 15.f ? 15.f : v);
            }
            double sq = 0, sq2 = 0, sx = 0, sqx = 0;
            for (int j = 0; j < 64; j++) { sq += q[j]; sq2 += (double)q[j] * q[j]; sx += x[j]; sqx += (double)q[j] * x[j]; }
            double det = 64.0 * sq2 - sq * sq;
            if (det > 0) {
                double sn = (64.0 * sqx - sq * sx) / det;
                if (sn > 0) { s = (float)sn; m = (float)((sx - sn * sq) / 64.0); }   /* else keep the previous (s, m) */
            }
        }
        s = h16r(s); m = h16r(m);                                 /* final codes with the stored f16 parameters */
        for (int j = 0; j < 64; j++) {
            float v = s > 0.f ? rintf((x[j] - m) / s) : 0.f;
            q[j] = (uint8_t)(v < 0.f ? 0.f : v > 15.f ? 15.f : v);
        }
        double e = 0;
        for (int j = 0; j < 64; j++) { double d = x[j] - ((double)q[j] * s + m); e += d * d; }
        if (best < 0 || e < best) { best = e; *s_out = s; *m_out = m; memcpy(q_out, q, 64); }
    }
    return best;
}

int vz_quant_bf16(const uint16_t *w, int M, int K, int q4, uint8_t *codes, uint16_t *s16, uint16_t *m16, double *err2) {
    if (!w || !codes || !s16 || !m16 || M <= 0 || K <= 0 || K % 64) return -1;
    const int G = K / 64;
    double e_tot = 0, w_tot = 0;
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : e_tot, w_tot)
    for (int r = 0; r < M; r++) {
        float x[64];
        uint8_t q[64];
        for (int g = 0; g < G; g++) {
            const uint16_t *src = w + (size_t)r * K + (size_t)g * 64;
            for (int j = 0; j < 64; j++) { x[j] = bf2f(src[j]); w_tot += (double)x[j] * x[j]; }
            float s = 0.f, m = 0.f;
            if (q4) {
                e_tot += q4_group(x, &s, &m, q);
                uint8_t *dst = codes + (size_t)r * (K / 2) + (size_t)g * 32;
                for (int j = 0; j < 32; j++) dst[j] = (uint8_t)(q[j] | (q[j + 32] << 4));
            } else {
                float am = 0.f;
                for (int j = 0; j < 64; j++) am = fabsf(x[j]) > am ? fabsf(x[j]) : am;
                s = h16r(am / 127.f);
                m = h16r(-128.f * s);
                uint8_t *dst = codes + (size_t)r * K + (size_t)g * 64;
                for (int j = 0; j < 64; j++) {
                    float v = s > 0.f ? rintf(x[j] / s) : 0.f;
                    v = v < -127.f ? -127.f : v > 127.f ? 127.f : v;
                    dst[j] = (uint8_t)(v + 128.f);
                    double d = x[j] - ((double)dst[j] * s + m);
                    e_tot += d * d;
                }
            }
            s16[(size_t)r * G + g] = h16b(s);
            m16[(size_t)r * G + g] = h16b(m);
        }
    }
    if (err2) { err2[0] = e_tot; err2[1] = w_tot; }
    return 0;
}

/* VOID NEURAL SHORTCUT: Y[T][M] = X[T][K] @ W^T with W stored as BF16 bits [M][K], read in place (no fp32 copy of the
 * whole matrix).  Each row is widened once into a per-thread buffer and reused for all T rows of X; fp32 products,
 * 16 fixed partial sums per output combined in a fixed order -> deterministic, independent of the thread count. */
int vz_matmul_bf16(const uint16_t *W, int M, int K, const float *X, int T, float *Y) {
    if (!W || !X || !Y || M <= 0 || K <= 0 || T <= 0 || (K % 16)) return -1;
    #pragma omp parallel
    {
        float *row = (float *)malloc(sizeof(float) * (size_t)K);
        #pragma omp for schedule(static)
        for (int r = 0; r < M; r++) {
            const uint16_t *w = W + (size_t)r * K;
            if (row) for (int k = 0; k < K; k++) row[k] = bf2f(w[k]);
            for (int t = 0; t < T; t++) {
                const float *x = X + (size_t)t * K;
                float acc[16] = {0};
                for (int k = 0; k < K; k += 16)
                    for (int j = 0; j < 16; j++) acc[j] += (row ? row[k + j] : bf2f(w[k + j])) * x[k + j];
                float s = 0.f;
                for (int j = 0; j < 16; j++) s += acc[j];
                Y[(size_t)t * M + r] = s;
            }
        }
        free(row);
    }
    return 0;
}
