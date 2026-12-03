/* VOID ZERO — S4: operations needed by recent model families (VZX v2 opcodes).
 *
 *   linear attention (state update / state scan), gated delta rule  -> VOP_LATT
 *   multi-head latent attention with a latent KV cache (absorbed)    -> VOP_MLA
 *   DSA-style sparse attention (indexer top-k + attention on it)     -> VOP_SATT
 *   sigmoid routing with bias correction and group-limited top-k     -> VOP_SROUTE
 *   (shared experts need no new op: a dense SwiGLU MLP added to the routed output)
 *
 * These are the CPU REFERENCE kernels of the new opcodes. They are checked against independent numpy formulations in
 * tests/test_ops2.py (e.g. MLA against the NON-absorbed form, sparse attention against masked dense attention), not
 * against themselves. All arithmetic is single precision with double sums for softmax normalisers, like VOP_ATT.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "vz_ops2.h"

/* ------------------------------------------------------------------------------------------------ linear attention
 * One head h, state S[dk][dv]. Per token t (in order: this IS the state scan; T = 1 is the state update):
 *   decay   : S[i][:] *= exp(g[t][h][i])            (g = log decay per key channel; g == NULL: no decay)
 *   mode 0  : S += k v^T                            (plain linear attention)
 *   mode 1  : u = beta[t][h] * (v - S^T k); S += k u^T   (gated delta rule, the KDA / Gated DeltaNet form)
 *   output  : o = S^T q
 * q, k: [T][H*dk]; v, o: [T][H*dv]; g: [T][H*dk] or NULL; beta: [T][H] or NULL (mode 1 needs beta). */
int vz_linattn(int H, int dk, int dv, int mode, float *S, const float *q, const float *k, const float *v,
               const float *g, const float *beta, int T, float *o) {
    if (H <= 0 || dk <= 0 || dv <= 0 || T < 0 || (mode != 0 && mode != 1) || (mode == 1 && !beta)) return -1;
    for (int h = 0; h < H; h++) {
        float *Sh = S + (size_t)h * dk * dv;
        float *u = malloc(sizeof(float) * dv);
        if (!u) return -2;
        for (int t = 0; t < T; t++) {
            const float *qt = q + (size_t)t * H * dk + (size_t)h * dk, *kt = k + (size_t)t * H * dk + (size_t)h * dk;
            const float *vt = v + (size_t)t * H * dv + (size_t)h * dv;
            if (g) {
                const float *gt = g + (size_t)t * H * dk + (size_t)h * dk;
                for (int i = 0; i < dk; i++) {
                    const float a = expf(gt[i]);
                    for (int j = 0; j < dv; j++) Sh[(size_t)i * dv + j] *= a;
                }
            }
            if (mode == 0) {
                for (int j = 0; j < dv; j++) u[j] = vt[j];
            } else {
                const float b = beta[(size_t)t * H + h];
                for (int j = 0; j < dv; j++) {
                    float s = 0.f;
                    for (int i = 0; i < dk; i++) s += Sh[(size_t)i * dv + j] * kt[i];
                    u[j] = b * (vt[j] - s);
                }
            }
            for (int i = 0; i < dk; i++)
                for (int j = 0; j < dv; j++) Sh[(size_t)i * dv + j] += kt[i] * u[j];
            float *ot = o + (size_t)t * H * dv + (size_t)h * dv;
            for (int j = 0; j < dv; j++) {
                float s = 0.f;
                for (int i = 0; i < dk; i++) s += Sh[(size_t)i * dv + j] * qt[i];
                ot[j] = s;
            }
        }
        free(u);
    }
    for (size_t i = 0; i < (size_t)H * dk * dv; i++) if (!isfinite(S[i])) return -3;   /* state blew up: report */
    return 0;
}

/* ------------------------------------------------------------------------------------------------ MLA (absorbed)
 * Latent cache rows j = 0 .. pos+T-1: c[j][r] (compressed KV, already normalised) and kr[j][dr] (shared rope key).
 * q: [T][H*(dn+dr)] (per head: dn "nope" part, then dr rope part, rope already applied).
 * Wuk: [H*dn][r] (k_nope = c Wuk_h^T), Wuv: [H*dv][r] (v = c Wuv_h^T).
 * Absorbed evaluation: ql_h = Wuk_h^T q_nope_h (r), score_j = (ql_h . c_j + q_rope_h . kr_j) * scale,
 * causal softmax over j <= pos+t, ctx_h = sum_j p_j c_j (r), out_h = Wuv_h ctx_h (dv). */
int vz_mla(int H, int dn, int dr, int dv, int r, const float *q, const float *c, const float *kr, const float *Wuk,
           const float *Wuv, int pos, int T, float scale, float *out) {
    if (H <= 0 || dn <= 0 || dr < 0 || dv <= 0 || r <= 0 || T < 0 || pos < 0) return -1;
    const int qd = dn + dr, n = pos + T;
    float *ql = malloc(sizeof(float) * r), *ctx = malloc(sizeof(float) * r), *sc = malloc(sizeof(float) * (n ? n : 1));
    if (!ql || !ctx || !sc) { free(ql); free(ctx); free(sc); return -2; }
    for (int t = 0; t < T; t++)
        for (int h = 0; h < H; h++) {
            const float *qn = q + (size_t)t * H * qd + (size_t)h * qd, *qr = qn + dn;
            for (int a = 0; a < r; a++) {
                float s = 0.f;
                for (int i = 0; i < dn; i++) s += Wuk[((size_t)h * dn + i) * r + a] * qn[i];
                ql[a] = s;
            }
            const int p = pos + t;
            float mx = -INFINITY;
            for (int j = 0; j <= p; j++) {
                float s = 0.f;
                for (int a = 0; a < r; a++) s += ql[a] * c[(size_t)j * r + a];
                for (int i = 0; i < dr; i++) s += qr[i] * kr[(size_t)j * dr + i];
                sc[j] = s * scale;
                if (sc[j] > mx) mx = sc[j];
            }
            double sum = 0;
            for (int j = 0; j <= p; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
            const float inv = (float)(1.0 / sum);
            for (int a = 0; a < r; a++) ctx[a] = 0.f;
            for (int j = 0; j <= p; j++) {
                const float pj = sc[j] * inv;
                for (int a = 0; a < r; a++) ctx[a] += pj * c[(size_t)j * r + a];
            }
            float *o = out + (size_t)t * H * dv + (size_t)h * dv;
            for (int i = 0; i < dv; i++) {
                float s = 0.f;
                for (int a = 0; a < r; a++) s += Wuv[((size_t)h * dv + i) * r + a] * ctx[a];
                o[i] = s;
            }
        }
    free(ql); free(ctx); free(sc);
    return 0;
}

/* ------------------------------------------------------------------------------------------------ DSA indexer
 * Index score of query t against cached position s <= pos+t:  I(t,s) = sum_h w[t][h] * relu(qI[t][h] . kI[s]).
 * Selects the topk highest positions (ties: lower position first); fewer if fewer positions exist. sel[t][topk]
 * receives the selected positions in ascending order, -1 padded; nsel[t] the count. */
int vz_dsa_select(int HI, int dI, const float *qI, const float *wI, const float *kI, int pos, int T, int topk,
                  int32_t *sel, int32_t *nsel) {
    if (HI <= 0 || dI <= 0 || topk <= 0 || T < 0 || pos < 0) return -1;
    const int n = pos + T;
    float *sc = malloc(sizeof(float) * (n ? n : 1));
    uint8_t *take = malloc(n ? n : 1);
    if (!sc || !take) { free(sc); free(take); return -2; }
    for (int t = 0; t < T; t++) {
        const int p = pos + t, cnt = p + 1;
        for (int s = 0; s <= p; s++) {
            float acc = 0.f;
            for (int h = 0; h < HI; h++) {
                float d = 0.f;
                for (int i = 0; i < dI; i++) d += qI[((size_t)t * HI + h) * dI + i] * kI[(size_t)s * dI + i];
                acc += wI[(size_t)t * HI + h] * (d > 0.f ? d : 0.f);
            }
            sc[s] = acc;
        }
        int32_t *st = sel + (size_t)t * topk;
        if (cnt <= topk) {
            for (int s = 0; s < topk; s++) st[s] = s < cnt ? s : -1;
            nsel[t] = cnt;
            continue;
        }
        memset(take, 0, cnt);
        for (int k = 0; k < topk; k++) {                      /* partial selection: O(topk * n), deterministic ties */
            int b = -1;
            for (int s = 0; s <= p; s++) if (!take[s] && (b < 0 || sc[s] > sc[b])) b = s;
            take[b] = 1;
        }
        int m = 0;
        for (int s = 0; s <= p; s++) if (take[s]) st[m++] = s;
        nsel[t] = m;
    }
    free(sc); free(take);
    return 0;
}

/* attention of q (nh heads, GQA over nkv) restricted to the selected positions (ascending), same arithmetic and
 * order as VOP_ATT: with every position selected the result is bit-identical to dense attention. */
int vz_sparse_attend(int nh, int nkv, int hd, const float *q, const float *K, const float *V, const int32_t *sel,
                     const int32_t *nsel, int topk, int T, float *out) {
    if (nh <= 0 || nkv <= 0 || nh % nkv || hd <= 0 || T < 0 || topk <= 0) return -1;
    const int qd = nh * hd, kvd = nkv * hd, grp = nh / nkv;
    const float scale = 1.0f / sqrtf((float)hd);
    float *sc = malloc(sizeof(float) * topk);
    if (!sc) return -2;
    for (int t = 0; t < T; t++)
        for (int hh = 0; hh < nh; hh++) {
            const int kh = hh / grp, m = nsel[t];
            const int32_t *st = sel + (size_t)t * topk;
            const float *qq = q + (size_t)t * qd + (size_t)hh * hd;
            float mx = -INFINITY;
            for (int a = 0; a < m; a++) {
                const float *kk = K + (size_t)st[a] * kvd + (size_t)kh * hd;
                float s = 0.f;
                for (int i = 0; i < hd; i++) s += qq[i] * kk[i];
                sc[a] = s * scale;
                if (sc[a] > mx) mx = sc[a];
            }
            double sum = 0;
            for (int a = 0; a < m; a++) { sc[a] = expf(sc[a] - mx); sum += sc[a]; }
            const float inv = (float)(1.0 / sum);
            float *o = out + (size_t)t * qd + (size_t)hh * hd;
            for (int i = 0; i < hd; i++) o[i] = 0.f;
            for (int a = 0; a < m; a++) {
                const float pj = sc[a] * inv;
                const float *vv = V + (size_t)st[a] * kvd + (size_t)kh * hd;
                for (int i = 0; i < hd; i++) o[i] += pj * vv[i];
            }
        }
    free(sc);
    return 0;
}

/* ------------------------------------------------------------------------------------------------ sigmoid routing
 * s = sigmoid(logit); choice score = s + bias (bias may be NULL). Group-limited selection (n_group > 1): the score of a
 * group is the sum of its two highest choice scores; the topk_group best groups stay eligible. Then the k highest
 * eligible choice scores are selected (ties: lower expert id). Weight = s (WITHOUT bias); if norm, divided by the sum
 * of selected weights; then multiplied by scale. ids/w: [T][k]. */
int vz_route_sigmoid(int T, int E, int k, const float *logits, const float *bias, int n_group, int topk_group, int norm,
                     float scale, int32_t *ids, float *w) {
    if (T < 0 || E <= 0 || k <= 0 || k > E || E > 4096) return -1;
    if (n_group < 1) n_group = 1;
    if (E % n_group || topk_group < 1 || topk_group > n_group) return -1;
    if (n_group > 1 && (E / n_group < 2 || k > topk_group * (E / n_group))) return -1;
    const int gs = E / n_group;
    float *s = malloc(sizeof(float) * E), *ch = malloc(sizeof(float) * E), *gsc = malloc(sizeof(float) * n_group);
    uint8_t *ok = malloc(E), *gk = malloc(n_group);
    if (!s || !ch || !gsc || !ok || !gk) { free(s); free(ch); free(gsc); free(ok); free(gk); return -2; }
    for (int t = 0; t < T; t++) {
        const float *l = logits + (size_t)t * E;
        for (int e = 0; e < E; e++) { s[e] = 1.0f / (1.0f + expf(-l[e])); ch[e] = s[e] + (bias ? bias[e] : 0.f); }
        if (n_group > 1) {
            for (int g = 0; g < n_group; g++) {
                float a = -INFINITY, b = -INFINITY;
                for (int e = g * gs; e < (g + 1) * gs; e++) {
                    if (ch[e] > a) { b = a; a = ch[e]; } else if (ch[e] > b) b = ch[e];
                }
                gsc[g] = a + b;
            }
            memset(gk, 0, n_group);
            for (int j = 0; j < topk_group; j++) {
                int b = -1;
                for (int g = 0; g < n_group; g++) if (!gk[g] && (b < 0 || gsc[g] > gsc[b])) b = g;
                gk[b] = 1;
            }
            for (int e = 0; e < E; e++) ok[e] = gk[e / gs];
        } else memset(ok, 1, E);
        double tot = 0;
        for (int j = 0; j < k; j++) {
            int b = -1;
            for (int e = 0; e < E; e++) if (ok[e] && (b < 0 || ch[e] > ch[b])) b = e;
            ok[b] = 0;
            ids[(size_t)t * k + j] = b; w[(size_t)t * k + j] = s[b]; tot += s[b];
        }
        for (int j = 0; j < k; j++) {
            float x = w[(size_t)t * k + j];
            if (norm) x = (float)(x / tot);
            w[(size_t)t * k + j] = x * scale;
        }
    }
    free(s); free(ch); free(gsc); free(ok); free(gk);
    return 0;
}
