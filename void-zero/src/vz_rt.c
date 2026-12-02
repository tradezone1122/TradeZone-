/* VOID ZERO — VOID ISA v0 reference runtime (phase 9, M1). See vz_rt.h.
 * The arithmetic of every instruction is a verbatim copy of the corresponding code in vz_llm.c (same order of
 * floating-point operations), so that compiled programs are bit-identical to the existing engine. */
#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>
#include "vz_rt.h"
#include "vz_ndp.h"

typedef struct {
    int kind, layer, n_suffix, n_exp;
    vz_tensor t;                       /* kind 0 */
    vz_tensor *et;                     /* kind 1: [n_exp][n_suffix] */
} rt_weight;

struct vz_rt {
    vzx_header h;
    char *str;
    vzx_reg *regs;
    vzx_inst *ins;
    rt_weight *w;
    int max_t, max_seq, topk;
    void **buf;                        /* register storage (non-region registers) */
    size_t *cap;                       /* capacity in elements */
    float **kv_k, **kv_v;              /* [layer] -> [max_seq][kvd] */
    int *kv_dim, n_layers;
    int backend, par;
    void *ndp;
    int T, pos, out_all, last_rows[1];
    double st[32];
    char err[256];
};

static char g_err[256];
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
const char *vz_rt_error(const vz_rt *rt) { return rt ? rt->err : g_err; }

static size_t rows_cap(const vz_rt *rt, const vzx_reg *r) {
    switch (r->rows) {
    case VZX_ROWS_FIXED: return r->rows_fixed;
    case VZX_ROWS_TK: return (size_t)rt->max_t * rt->topk;
    default: return (size_t)rt->max_t;                     /* T, N, OUT */
    }
}

static int is_region_reg(const vzx_reg *r) { return r->rows == VZX_ROWS_N; }

/* ----------------------------------------------------------------------------------------------- load */
vz_rt *vz_rt_load(const char *path, vz_llm *model, int max_t, int max_seq) {
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(g_err, sizeof g_err, "cannot open %s", path); return NULL; }
    vz_rt *rt = calloc(1, sizeof *rt);
    rt->max_t = max_t; rt->max_seq = max_seq;
    if (fread(&rt->h, sizeof rt->h, 1, f) != 1 || rt->h.magic != VZX_MAGIC || rt->h.version != VZX_VERSION) {
        snprintf(g_err, sizeof g_err, "%s: not a VZX v%d program", path, VZX_VERSION); fclose(f); free(rt); return NULL;
    }
    const vzx_header *h = &rt->h;
    rt->topk = h->topk ? (int)h->topk : 1;
    rt->str = malloc(h->n_str_bytes + 1);
    rt->regs = malloc(sizeof(vzx_reg) * (h->n_regs + 1));
    vzx_weight *ws = malloc(sizeof(vzx_weight) * (h->n_weights + 1));
    rt->ins = malloc(sizeof(vzx_inst) * (h->n_insts + 1));
    int ok = fread(rt->str, 1, h->n_str_bytes, f) == h->n_str_bytes &&
             fread(rt->regs, sizeof(vzx_reg), h->n_regs, f) == h->n_regs &&
             fread(ws, sizeof(vzx_weight), h->n_weights, f) == h->n_weights &&
             fread(rt->ins, sizeof(vzx_inst), h->n_insts, f) == h->n_insts;
    fclose(f);
    rt->str[h->n_str_bytes] = 0;
    if (!ok) { snprintf(g_err, sizeof g_err, "%s: truncated program", path); free(ws); vz_rt_close(rt); return NULL; }
    /* bind weights by name from the VZM model */
    const vzm_header *mh = vz_llm_header(model);
    rt->w = calloc(h->n_weights + 1, sizeof(rt_weight));
    for (uint32_t i = 0; i < h->n_weights; i++) {
        rt_weight *w = &rt->w[i];
        w->kind = (int)ws[i].kind; w->layer = ws[i].layer;
        if (ws[i].name >= h->n_str_bytes) ok = 0;
        if (!ok) break;
        if (w->kind == 0) {
            if (vz_llm_tensor(model, rt->str + ws[i].name, &w->t)) {
                snprintf(g_err, sizeof g_err, "weight '%s' not found in the model (or model not in RAM mode)", rt->str + ws[i].name);
                ok = 0; break;
            }
        } else {
            w->n_suffix = (int)ws[i].n_suffix; w->n_exp = (int)mh->n_experts;
            if (w->n_suffix < 1 || w->n_suffix > 4 || !w->n_exp) { snprintf(g_err, sizeof g_err, "bad expert set"); ok = 0; break; }
            w->et = calloc((size_t)w->n_exp * w->n_suffix, sizeof(vz_tensor));
            for (int e = 0; e < w->n_exp && ok; e++)
                for (int s = 0; s < w->n_suffix; s++) {
                    char nm[160];
                    snprintf(nm, sizeof nm, rt->str + ws[i].name, e);
                    strncat(nm, rt->str + ws[i].suffix[s], sizeof nm - strlen(nm) - 1);
                    if (vz_llm_tensor(model, nm, &w->et[e * w->n_suffix + s])) {
                        snprintf(g_err, sizeof g_err, "expert weight '%s' not found", nm); ok = 0; break;
                    }
                }
        }
    }
    free(ws);
    if (!ok) { vz_rt_close(rt); return NULL; }
    /* validate instructions (operands in range) */
    for (uint32_t i = 0; i < h->n_insts && ok; i++) {
        const vzx_inst *in = &rt->ins[i];
        if (in->op >= VOP_N) ok = 0;
        for (int k = 0; k < 6; k++) if (in->o[k] != 0xFFFF && in->o[k] >= h->n_regs) ok = 0;
        if (!ok) snprintf(g_err, sizeof g_err, "instruction %u: bad opcode or register", i);
        if (in->op == VOP_KVW && (int)in->imm[0] + 1 > rt->n_layers) rt->n_layers = (int)in->imm[0] + 1;
    }
    if (!ok) { vz_rt_close(rt); return NULL; }
    /* register storage (region registers are allocated per expert at dispatch time) */
    rt->buf = calloc(h->n_regs, sizeof(void *));
    rt->cap = calloc(h->n_regs, sizeof(size_t));
    for (uint32_t r = 0; r < h->n_regs; r++) {
        if (is_region_reg(&rt->regs[r])) continue;
        rt->cap[r] = rows_cap(rt, &rt->regs[r]) * rt->regs[r].cols;
        rt->buf[r] = calloc(rt->cap[r] ? rt->cap[r] : 1, 4);
        rt->st[16] += (double)rt->cap[r] * 4;
    }
    rt->kv_k = calloc(rt->n_layers + 1, sizeof(float *)); rt->kv_v = calloc(rt->n_layers + 1, sizeof(float *));
    rt->kv_dim = calloc(rt->n_layers + 1, sizeof(int));
    return rt;
}

void vz_rt_close(vz_rt *rt) {
    if (!rt) return;
    if (rt->buf) for (uint32_t r = 0; r < rt->h.n_regs; r++) free(rt->buf[r]);
    if (rt->w) for (uint32_t i = 0; i < rt->h.n_weights; i++) free(rt->w[i].et);
    for (int l = 0; l < rt->n_layers && rt->kv_k; l++) { free(rt->kv_k[l]); free(rt->kv_v[l]); }
    free(rt->kv_k); free(rt->kv_v); free(rt->kv_dim);
    free(rt->buf); free(rt->cap); free(rt->w); free(rt->str); free(rt->regs); free(rt->ins); free(rt);
}

int vz_rt_set_backend(vz_rt *rt, int backend, void *ndp, int par) {
    if (backend == VZ_BK_NDP && !ndp) return -1;
    rt->backend = backend; rt->ndp = ndp; rt->par = par;
    return 0;
}

/* ----------------------------------------------------------------------------------------------- execution */
typedef struct {
    vz_rt *rt;
    void **buf;                        /* register -> data for this context */
    int N, expert;                     /* region context */
} rt_ctx;

static int nrows(const rt_ctx *c, const vzx_reg *r) {
    switch (r->rows) {
    case VZX_ROWS_FIXED: return (int)r->rows_fixed;
    case VZX_ROWS_T: return c->rt->T;
    case VZX_ROWS_TK: return c->rt->T * c->rt->topk;
    case VZX_ROWS_N: return c->N;
    default: return c->rt->out_all ? c->rt->T : 1;
    }
}

static const vz_tensor *weight_of(const rt_ctx *c, uint32_t imm, int *err) {
    vz_rt *rt = c->rt;
    if (imm & VZX_W_EXPERT) {
        if (c->expert < 0) { *err = 1; return NULL; }
        /* the active expert set is passed through c->N's dispatch; stored in rt->st? -> use the set index in imm */
        const uint32_t set = (imm >> 4) & 0x7FF, s = imm & 0xF;
        if (set >= rt->h.n_weights || rt->w[set].kind != 1 || (int)s >= rt->w[set].n_suffix) { *err = 1; return NULL; }
        return &rt->w[set].et[c->expert * rt->w[set].n_suffix + s];
    }
    if (imm >= rt->h.n_weights || rt->w[imm].kind != 0) { *err = 1; return NULL; }
    return &rt->w[imm].t;
}

static double imm_double(const vzx_inst *in, int k) { double d; memcpy(&d, &in->imm[k], 8); return d; }

static int exec(rt_ctx *c, uint32_t first, uint32_t count);

typedef struct {
    rt_ctx *c;
    const vzx_inst *in;
    float *arena;
    size_t per_row;
    const int *st0, *tok, *needed;
    const float *xn;
    int d, nregs;
    uint32_t r0, rn;
} region_job;

/* run the dispatch region for the ci-th needed expert on its gathered rows, in private register storage */
static int region_one(const region_job *j, int ci) {
    vz_rt *rt = j->c->rt;
    void **b = malloc(sizeof(void *) * j->nregs);
    memcpy(b, j->c->buf, sizeof(void *) * j->nregs);
    const int n = j->st0[ci + 1] - j->st0[ci];
    size_t off = 0;
    for (int r = 0; r < j->nregs; r++)
        if (is_region_reg(&rt->regs[r])) { b[r] = j->arena + j->per_row * (size_t)j->st0[ci] + off * n; off += rt->regs[r].cols; }
    float *X = b[j->in->o[4]];
    for (int k = 0; k < n; k++) memcpy(X + (size_t)k * j->d, j->xn + (size_t)j->tok[j->st0[ci] + k] * j->d, sizeof(float) * j->d);
    rt_ctx cc = {rt, b, n, j->needed[ci]};
    const int r = exec(&cc, j->r0, j->rn);
    free(b);
    return r;
}

static int op_dsp(rt_ctx *c, const vzx_inst *in) {
    vz_rt *rt = c->rt;
    const int T = rt->T, K = rt->topk;
    const vzx_reg *rx = &rt->regs[in->o[1]], *rout = &rt->regs[in->o[0]], *rin = &rt->regs[in->o[4]], *rres = &rt->regs[in->o[5]];
    const int d = (int)rx->cols, dout = (int)rout->cols;
    const float *xn = c->buf[in->o[1]], *wsel = c->buf[in->o[3]];
    const int32_t *sel = c->buf[in->o[2]];
    float *out = c->buf[in->o[0]];
    const uint32_t set = in->imm[0];
    if (set >= rt->h.n_weights || rt->w[set].kind != 1 || (int)rin->cols != d || (int)rres->cols != dout) return -10;
    const int E = rt->w[set].n_exp;
    int cnt[1024] = {0}, needed[1024], nneed = 0;
    if (E > 1024) return -10;
    for (int i = 0; i < T * K; i++) { if (sel[i] < 0 || sel[i] >= E) return -11; cnt[sel[i]]++; }
    for (int e = 0; e < E; e++) if (cnt[e]) needed[nneed++] = e;
    memset(out, 0, sizeof(float) * (size_t)T * dout);
    /* assignments, expert by expert, token by token (the order of vz_llm's moe_block) */
    int *tok = malloc(sizeof(int) * T * K), *st0 = malloc(sizeof(int) * (nneed + 1));
    float *tw = malloc(sizeof(float) * T * K);
    st0[0] = 0;
    for (int ci = 0; ci < nneed; ci++) {
        int n = 0;
        for (int t = 0; t < T; t++)
            for (int k = 0; k < K; k++)
                if (sel[t * K + k] == needed[ci]) { tok[st0[ci] + n] = t; tw[st0[ci] + n] = wsel[t * K + k]; n++; }
        st0[ci + 1] = st0[ci] + n;
    }
    rt->st[21] += nneed;
    if (rt->backend == VZ_BK_NDP && (in->imm[3] & 1) && d == dout) {
        int *cnts = malloc(sizeof(int) * (nneed ? nneed : 1));
        for (int ci = 0; ci < nneed; ci++) cnts[ci] = st0[ci + 1] - st0[ci];
        const int rc = vz_ndp_expert_fn(rt->ndp, rt->w[set].layer, nneed, needed, cnts, tok, tw, xn, T, d, out);
        free(cnts);
        if (rc == 0) {
            rt->st[18] += 16.0 + 8.0 * nneed + 8.0 * st0[nneed] + 4.0 * T * d;
            rt->st[19] += 4.0 * T * d;
            free(tok); free(st0); free(tw);
            return 0;
        }
        rt->st[22] += 1;                                   /* device error: run the region locally */
        memset(out, 0, sizeof(float) * (size_t)T * dout);
    }
    /* region registers: private storage per expert (so experts can run in parallel) */
    const uint32_t r0 = in->imm[1], rn = in->imm[2];
    const int nregs = (int)rt->h.n_regs, na = st0[nneed];
    size_t per_row = 0;
    for (int r = 0; r < nregs; r++) if (is_region_reg(&rt->regs[r])) per_row += rt->regs[r].cols;
    float *arena = malloc(sizeof(float) * (per_row * (size_t)(na ? na : 1)));
    int rc = 0;
    const int par = rt->par && T <= 16 && nneed > 1;
    /* serial: each region's kernels use all threads (row-parallel), as vz_llm with expert-parallel off.
     * parallel: one expert per thread with single-threaded kernels (nested regions are serialised). Note that an
     * OpenMP "parallel if(0)" region would still make the kernels nested -> single-threaded, so the serial path
     * must not open a parallel region at all. */
    region_job job = {c, in, arena, per_row, st0, tok, needed, xn, d, nregs, r0, rn};
    if (par) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int ci = 0; ci < nneed; ci++) { const int r = region_one(&job, ci); if (r) rc = r; }
    } else {
        for (int ci = 0; ci < nneed && !rc; ci++) rc = region_one(&job, ci);
    }
    if (!rc)                                               /* ordered reduction: expert by expert */
        for (int ci = 0; ci < nneed; ci++) {
            const int n = st0[ci + 1] - st0[ci];
            size_t off = 0;
            for (int r = 0; r < (int)in->o[5]; r++) if (is_region_reg(&rt->regs[r])) off += rt->regs[r].cols;
            const float *y = arena + per_row * (size_t)st0[ci] + off * n;
            for (int j = 0; j < n; j++)
                for (int i = 0; i < dout; i++) out[(size_t)tok[st0[ci] + j] * dout + i] += tw[st0[ci] + j] * y[(size_t)j * dout + i];
        }
    free(arena); free(tok); free(st0); free(tw);
    return rc;
}

static int exec(rt_ctx *c, uint32_t first, uint32_t count) {
    vz_rt *rt = c->rt;
    const int in_region = c->expert >= 0;
    for (uint32_t pc = first; pc < first + count; pc++) {
        const vzx_inst *in = &rt->ins[pc];
        const double t0 = in_region ? 0 : now();
        int err = 0;
        void **B = c->buf;
        switch (in->op) {
        case VOP_END: return 0;
        case VOP_EMB: {
            const vz_tensor *W = weight_of(c, in->imm[0], &err);
            if (err) break;
            const int32_t *ids = B[in->o[1]];
            const int n = nrows(c, &rt->regs[in->o[1]]), K = W->K;
            float *y = B[in->o[0]];
            for (int t = 0; t < n; t++) {
                if (ids[t] < 0 || ids[t] >= W->M) { err = 2; break; }
                vz_dequant_row(W, ids[t], y + (size_t)t * K);
            }
            break;
        }
        case VOP_NORM: {
            const int cols = (int)rt->regs[in->o[1]].cols, n = nrows(c, &rt->regs[in->o[1]]);
            const float *x = B[in->o[1]];
            float *y = B[in->o[0]];
            const vz_tensor *W = in->imm[0] == 0xFFFFFFFFu ? NULL : weight_of(c, in->imm[0], &err);
            if (err) break;
            const double eps = imm_double(in, 2);
            for (int t = 0; t < n; t++) {
                if (in->imm[1] == VNORM_LAYER_NOAFFINE) vz_layernorm_noaffine(x + (size_t)t * cols, cols, eps, y + (size_t)t * cols);
                else vz_rmsnorm(x + (size_t)t * cols, (const float *)W->w, cols, eps, y + (size_t)t * cols);
            }
            break;
        }
        case VOP_QMV: {
            const vz_tensor *W = weight_of(c, in->imm[0], &err);
            if (err) break;
            const vzx_reg *rx = &rt->regs[in->o[1]];
            int n = nrows(c, rx), r0 = 0;
            /* LAST: only the last row, unless the destination is an OUT register and the run asked for all rows */
            if ((in->flags & VZX_FLAG_LAST) && !(rt->regs[in->o[0]].rows == VZX_ROWS_OUT && rt->out_all)) { r0 = n - 1; n = 1; }
            if ((int)rx->cols != W->K || (int)rt->regs[in->o[0]].cols != W->M) { err = 3; break; }
            vz_matmul(W, (const float *)B[in->o[1]] + (size_t)r0 * W->K, n, B[in->o[0]]);
            break;
        }
        case VOP_MAP: {
            const vzx_reg *ra = &rt->regs[in->o[0]];
            const size_t n = (size_t)nrows(c, ra) * ra->cols;
            float *y = B[in->o[0]];
            const float *a = B[in->o[1]], *b = in->o[2] != 0xFFFF ? B[in->o[2]] : NULL;
            switch (in->imm[0]) {
            case VMAP_ADD: for (size_t i = 0; i < n; i++) y[i] = a[i] + b[i]; break;
            case VMAP_MUL: for (size_t i = 0; i < n; i++) y[i] = a[i] * b[i]; break;
            case VMAP_COPY: if (y != a) memcpy(y, a, n * 4); break;
            case VMAP_SILU_MUL: for (size_t i = 0; i < n; i++) { float v = a[i]; y[i] = v / (1.f + expf(-v)) * b[i]; } break;
            case VMAP_SILU: for (size_t i = 0; i < n; i++) { float v = a[i]; y[i] = v / (1.f + expf(-v)); } break;
            default: err = 4;
            }
            break;
        }
        case VOP_CLIP: {
            const vzx_reg *ra = &rt->regs[in->o[0]];
            const size_t n = (size_t)nrows(c, ra) * ra->cols;
            float cc; memcpy(&cc, &in->imm[0], 4);
            float *y = B[in->o[0]];
            for (size_t i = 0; i < n; i++) y[i] = y[i] < -cc ? -cc : y[i] > cc ? cc : y[i];
            break;
        }
        case VOP_ROPE: {
            const vzx_reg *ra = &rt->regs[in->o[0]];
            const int n = nrows(c, ra), cols = (int)ra->cols;
            float *y = B[in->o[0]];
            for (int t = 0; t < n; t++) vz_rope(y + (size_t)t * cols, (int)in->imm[0], (int)in->imm[1], rt->pos + t, imm_double(in, 2));
            break;
        }
        case VOP_KVW: {
            const int l = (int)in->imm[0], kvd = (int)rt->regs[in->o[1]].cols, n = nrows(c, &rt->regs[in->o[1]]);
            if (!rt->kv_k[l]) {
                rt->kv_k[l] = calloc((size_t)rt->max_seq * kvd, 4); rt->kv_v[l] = calloc((size_t)rt->max_seq * kvd, 4);
                rt->kv_dim[l] = kvd; rt->st[17] += 2.0 * rt->max_seq * kvd * 4;
            }
            if (rt->pos + n > rt->max_seq || kvd != rt->kv_dim[l]) { err = 5; break; }
            memcpy(rt->kv_k[l] + (size_t)rt->pos * kvd, B[in->o[1]], sizeof(float) * (size_t)n * kvd);
            memcpy(rt->kv_v[l] + (size_t)rt->pos * kvd, B[in->o[2]], sizeof(float) * (size_t)n * kvd);
            break;
        }
        case VOP_ATT: {
            const int l = (int)in->imm[0], nh = (int)in->imm[1], nkv = (int)in->imm[2], hd = (int)in->imm[3];
            const int T = nrows(c, &rt->regs[in->o[1]]), qd = nh * hd, kvd = nkv * hd, grp = nh / nkv, pos = rt->pos;
            if (!rt->kv_k[l] || rt->kv_dim[l] != kvd) { err = 6; break; }
            const float *q = B[in->o[1]], *K = rt->kv_k[l], *Vv = rt->kv_v[l];
            float *att = B[in->o[0]];
            const float scale = 1.0f / sqrtf((float)hd);
            #pragma omp parallel
            {
                float *sc = malloc(sizeof(float) * (pos + T));
                #pragma omp for collapse(2) schedule(dynamic, 1)
                for (int t = 0; t < T; t++)
                    for (int hh = 0; hh < nh; hh++) {
                        const int p = pos + t, kh = hh / grp;
                        const float *qq = q + (size_t)t * qd + (size_t)hh * hd;
                        float mx = -INFINITY;
                        for (int j = 0; j <= p; j++) {
                            const float *kk = K + (size_t)j * kvd + (size_t)kh * hd;
                            float s = 0.f;
                            for (int i = 0; i < hd; i++) s += qq[i] * kk[i];
                            sc[j] = s * scale;
                            if (sc[j] > mx) mx = sc[j];
                        }
                        double sum = 0;
                        for (int j = 0; j <= p; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
                        const float inv = (float)(1.0 / sum);
                        float *o = att + (size_t)t * qd + (size_t)hh * hd;
                        for (int i = 0; i < hd; i++) o[i] = 0.f;
                        for (int j = 0; j <= p; j++) {
                            const float pj = sc[j] * inv;
                            const float *vv = Vv + (size_t)j * kvd + (size_t)kh * hd;
                            for (int i = 0; i < hd; i++) o[i] += pj * vv[i];
                        }
                    }
                free(sc);
            }
            break;
        }
        case VOP_ROUTE: {
            const int K = (int)in->imm[0], T = nrows(c, &rt->regs[in->o[2]]), E = (int)rt->regs[in->o[2]].cols;
            if (K != rt->topk || E > 256) { err = 7; break; }
            int32_t *sel = B[in->o[0]];
            float *wsel = B[in->o[1]];
            const float *rl = B[in->o[2]];
            for (int t = 0; t < T; t++) {                  /* softmax over experts, then top-k (vz_llm moe_block) */
                const float *r = rl + (size_t)t * E;
                float mx = r[0], p[256];
                for (int e = 1; e < E; e++) if (r[e] > mx) mx = r[e];
                double sum = 0;
                for (int e = 0; e < E; e++) { p[e] = expf(r[e] - mx); sum += p[e]; }
                for (int e = 0; e < E; e++) p[e] = (float)(p[e] / sum);
                double tot = 0;
                for (int k = 0; k < K; k++) {
                    int b = -1;
                    for (int e = 0; e < E; e++) {
                        int taken = 0;
                        for (int j = 0; j < k; j++) if (sel[t * K + j] == e) { taken = 1; break; }
                        if (!taken && (b < 0 || p[e] > p[b])) b = e;
                    }
                    sel[t * K + k] = b; wsel[t * K + k] = p[b]; tot += p[b];
                }
                if (in->imm[1]) for (int k = 0; k < K; k++) wsel[t * K + k] = (float)(wsel[t * K + k] / tot);
            }
            break;
        }
        case VOP_DSP:
            if (in_region) { err = 8; break; }
            err = op_dsp(c, in);
            break;
        case VOP_BIAS: {
            const vz_tensor *W = weight_of(c, in->imm[0], &err);
            if (err) break;
            const vzx_reg *ra = &rt->regs[in->o[0]];
            const int n = nrows(c, ra), M = (int)ra->cols;
            const float *bb = (const float *)W->w;
            float *y = B[in->o[0]];
            for (int t = 0; t < n; t++)
                for (int i = 0; i < M; i++) y[(size_t)t * M + i] += bb[i];
            break;
        }
        default: err = 9;
        }
        if (err) {
            snprintf(rt->err, sizeof rt->err, "instruction %u (op %d) failed: code %d", pc, in->op, err);
            return err < 0 ? err : -100 - err;
        }
        if (!in_region) { rt->st[2 + (in->op < 14 ? in->op : 13)] += now() - t0; rt->st[1] += 1; }
    }
    return 0;
}

int vz_rt_set_input(vz_rt *rt, int reg, const void *data, int rows) {
    if (reg < 0 || reg >= (int)rt->h.n_regs || is_region_reg(&rt->regs[reg])) return -1;
    const size_t n = (size_t)rows * rt->regs[reg].cols;
    if (n > rt->cap[reg]) return -2;
    memcpy(rt->buf[reg], data, n * 4);
    return 0;
}

int vz_rt_run(vz_rt *rt, const int32_t *tokens, int T, int pos, int out_all, void *out) {
    if (T < 1 || T > rt->max_t || pos < 0 || pos + T > rt->max_seq) { snprintf(rt->err, sizeof rt->err, "bad T/pos"); return -1; }
    const double t0 = now();
    rt->T = T; rt->pos = pos; rt->out_all = out_all;
    if (tokens) vz_rt_set_input(rt, (int)rt->h.in_reg, tokens, T);
    rt_ctx c = {rt, rt->buf, 0, -1};
    const int rc = exec(&c, 0, rt->h.n_insts);
    if (!rc && out) {
        const vzx_reg *r = &rt->regs[rt->h.out_reg];
        memcpy(out, rt->buf[rt->h.out_reg], (size_t)nrows(&c, r) * r->cols * 4);
    }
    rt->st[0] += 1; rt->st[20] += now() - t0;
    return rc;
}

int vz_rt_get(vz_rt *rt, int reg, void *out, int *rows, int *cols) {
    if (reg < 0 || reg >= (int)rt->h.n_regs || is_region_reg(&rt->regs[reg])) return -1;
    rt_ctx c = {rt, rt->buf, 0, -1};
    const int n = nrows(&c, &rt->regs[reg]);
    if (rows) *rows = n;
    if (cols) *cols = (int)rt->regs[reg].cols;
    if (out) memcpy(out, rt->buf[reg], (size_t)n * rt->regs[reg].cols * 4);
    return 0;
}

void vz_rt_stats(const vz_rt *rt, double out[32]) { memcpy(out, rt->st, sizeof rt->st); }
void vz_rt_reset_stats(vz_rt *rt) {
    const double regb = rt->st[16], kvb = rt->st[17];
    memset(rt->st, 0, sizeof rt->st);
    rt->st[16] = regb; rt->st[17] = kvb;
}
