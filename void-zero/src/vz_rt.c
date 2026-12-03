/* VOID ZERO — VOID ISA v0 reference runtime (phase 9, M1). See vz_rt.h.
 * The arithmetic of every instruction is a verbatim copy of the corresponding code in vz_llm.c (same order of
 * floating-point operations), so that compiled programs are bit-identical to the existing engine. */
#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "vz_rt.h"
#include "vz_ops2.h"
#include "vz_ndp.h"
#include "vz_fpga.h"

typedef struct {
    int kind, layer, n_suffix, n_exp;
    vz_tensor t;                       /* kind 0, bound once (RAM model, or a resident global in stream mode) */
    vz_tensor *et;                     /* kind 1 (RAM model): [n_exp][n_suffix] */
    int idx, tlayer;                   /* stream mode: VZM tensor index and its layer (-1 = global) */
    int rows_only;                     /* stream mode: embedding table not resident -> rows read on demand */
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
    /* S4 (VZX v2) per-layer state: linear-attention state, MLA latent cache, DSA index-key cache */
    float **lin_S; int *lin_pos; size_t *lin_n;
    float **mla_c, **mla_r; uint32_t *mla_dims;
    float **ik; int *ik_dim;
    int backend, par;
    void *ndp;
    vz_fdev *fdev;                     /* H1.6: VZ_BK_FPGA device (real driver: none; or the labelled MOCK model) */
    int fpga_timeout_ms;
    uint64_t fpga_rows, fpga_fallback, fpga_cpu;
    int T, pos, out_all, last_rows[1];
    /* phase 10B: weights served by the engine's storage-streaming machinery */
    vz_llm *m;
    int stream, n_mlayers, cur_layer, next_layer;
    int kv_engine;                     /* phase 10E: 1 = the engine's paged KV (F32 exact or INT8, budget-aware) */
    vz_trace_rec *tr; int tr_cap, tr_n;  /* phase 11: execution trace */
    const uint8_t *cur_base;
    int *inst_layer;                   /* layer whose weights instruction i uses (-1: none) */
    double st[32];
    char err[256];
};

static char g_err[256];
/* phase 10D: element-wise / row-wise instructions run on all threads above these sizes. Every element or row is
 * computed by exactly one thread with the same arithmetic as before, so results do not depend on the thread count
 * (deterministic, bit-identical); below the thresholds the OpenMP fork/join would cost more than the work. */
#define PAR_ROWS 4
#define PAR_ELEMS 32768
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


/* ----------------------------------------------------------------------------------------------- validation
 * Phase 17: a VZX file is untrusted input. Everything the interpreter later relies on is checked once here, so a
 * malformed or malicious program is rejected with a reason instead of reaching out-of-bounds memory. */
#define VZX_MAX_COLS (1u << 24)
#define VZX_MAX_LAYERS 4096

static const char *validate_tables(const vz_rt *rt, const vzx_weight *ws) {
    const vzx_header *h = &rt->h;
    for (uint32_t r = 0; r < h->n_regs; r++) {
        const vzx_reg *g = &rt->regs[r];
        if (g->dtype > VZX_I32) return "register dtype";
        if (g->rows > VZX_ROWS_OUT) return "register rows kind";
        if (g->cols == 0 || g->cols > VZX_MAX_COLS) return "register column count";
        if (g->rows == VZX_ROWS_FIXED && (g->rows_fixed == 0 || g->rows_fixed > (1u << 20))) return "fixed row count";
        if ((double)rows_cap(rt, g) * g->cols > 2147483647.0) return "register size overflow";
        if (g->name >= h->n_str_bytes && h->n_str_bytes) return "register name offset";
    }
    /* S8 (found by libFuzzer): vz_rt_run copies the whole out_reg to the caller, so its row kind must be one the run
     * API defines (vz_rt_out_size). The token shape of in_reg is checked per run (programs may feed in_reg with
     * vz_rt_set_input instead of token ids). */
    const vzx_reg *orr = &rt->regs[h->out_reg];
    if (orr->rows == VZX_ROWS_N || orr->rows == VZX_ROWS_TK) return "output register row kind";
    for (uint32_t i = 0; i < h->n_weights; i++) {
        const vzx_weight *w = &ws[i];
        if (w->kind > 1) return "weight kind";
        if (w->name >= h->n_str_bytes) return "weight name offset";
        if (w->kind == 1) {
            if (w->n_suffix < 1 || w->n_suffix > 4) return "expert suffix count";
            for (uint32_t k = 0; k < w->n_suffix; k++) if (w->suffix[k] >= h->n_str_bytes) return "expert suffix offset";
            /* the expert prefix is used as a printf format: exactly one %d and no other conversion */
            const char *fmt = rt->str + w->name;
            int pct = 0;
            for (const char *c = fmt; *c; c++) if (*c == '%') { if (c[1] != 'd') return "expert prefix format"; pct++; c++; }
            if (pct != 1 || strlen(fmt) > 120) return "expert prefix format";
            for (uint32_t k = 0; k < w->n_suffix; k++) if (strchr(rt->str + w->suffix[k], '%') || strlen(rt->str + w->suffix[k]) > 30) return "expert suffix";
            if (w->layer < 0 || w->layer >= VZX_MAX_LAYERS) return "expert set layer";
        }
    }
    return NULL;
}

static int rok(const vz_rt *rt, uint16_t r) { return r != 0xFFFF && r < rt->h.n_regs; }

static const char *check_weight(const vz_rt *rt, const vzx_weight *unused, uint32_t imm, int in_region) {
    (void)unused;
    if (imm & VZX_W_EXPERT) {
        const uint32_t set = (imm >> 4) & 0x7FF, sfx = imm & 0xF;
        if (!in_region) return "expert-relative weight outside a dispatch region";
        if (set >= rt->h.n_weights || rt->w[set].kind != 1 || (int)sfx >= rt->w[set].n_suffix) return "expert weight reference";
        return NULL;
    }
    if (imm >= rt->h.n_weights || rt->w[imm].kind != 0) return "weight reference";
    return NULL;
}

static const char *check_inst(const vz_rt *rt, const vzx_inst *in, int in_region) {
    const vzx_reg *R = rt->regs;
#define REQ(k) do { if (!rok(rt, in->o[k])) return "missing or invalid register operand"; } while (0)
#define F32(k) do { if (R[in->o[k]].dtype != VZX_F32) return "operand must be f32"; } while (0)
#define SAME(a, b) do { if (R[in->o[a]].cols != R[in->o[b]].cols || R[in->o[a]].rows != R[in->o[b]].rows || R[in->o[a]].rows_fixed != R[in->o[b]].rows_fixed) return "operand shapes differ"; } while (0)
    for (int k = 0; k < 6; k++) if (in->o[k] != 0xFFFF && in->o[k] >= rt->h.n_regs) return "register out of range";
    for (int k = 0; k < 6; k++) {                          /* region code touches only region registers, and vice versa */
        if (in->o[k] == 0xFFFF) continue;
        const int reg_is_region = is_region_reg(&R[in->o[k]]);
        if (in_region && !reg_is_region) return "region instruction uses a non-region register";
        if (!in_region && reg_is_region && !(in->op == VOP_DSP && k >= 4)) return "region register used outside its region";
    }
    switch (in->op) {
    case VOP_END: return in_region ? "END inside a region" : NULL;
    case VOP_EMB: if (in_region) return "EMB in a region"; REQ(0); REQ(1); F32(0); if (R[in->o[1]].dtype != VZX_I32) return "EMB ids must be i32";
                  return check_weight(rt, NULL, in->imm[0], 0);
    case VOP_NORM: REQ(0); REQ(1); F32(0); F32(1); SAME(0, 1); if (in->imm[1] > VNORM_LAYER_NOAFFINE) return "norm kind";
                   if (in->imm[1] == VNORM_RMS && in->imm[0] == 0xFFFFFFFFu) return "RMS norm needs a weight";
                   return in->imm[0] == 0xFFFFFFFFu ? NULL : check_weight(rt, NULL, in->imm[0], in_region);
    case VOP_QMV: REQ(0); REQ(1); F32(0); F32(1); if (in->flags & ~VZX_FLAG_LAST) return "QMV flags";
                  return check_weight(rt, NULL, in->imm[0], in_region);
    case VOP_MAP: REQ(0); REQ(1); F32(0); F32(1); SAME(0, 1);
                  if (in->imm[0] > VMAP_SILU) return "MAP function";
                  if (in->imm[0] != VMAP_COPY && in->imm[0] != VMAP_SILU) { REQ(2); F32(2); SAME(0, 2); }
                  return NULL;
    case VOP_CLIP: REQ(0); F32(0); return NULL;
    case VOP_ROPE: REQ(0); F32(0);
                   if (!in->imm[0] || !in->imm[1] || (in->imm[1] & 1) || (uint64_t)in->imm[0] * in->imm[1] != R[in->o[0]].cols) return "RoPE heads x dim must equal the columns";
                   return NULL;
    case VOP_KVW: if (in_region) return "KVW in a region"; REQ(1); REQ(2); F32(1); F32(2); SAME(1, 2);
                  if (in->imm[0] >= VZX_MAX_LAYERS) return "KV layer";
                  return NULL;
    case VOP_ATT: if (in_region) return "ATT in a region"; REQ(0); REQ(1); F32(0); F32(1); SAME(0, 1);
                  if (in->imm[0] >= VZX_MAX_LAYERS || !in->imm[1] || !in->imm[2] || !in->imm[3] || in->imm[1] % in->imm[2] ||
                      (uint64_t)in->imm[1] * in->imm[3] != R[in->o[1]].cols) return "attention geometry";
                  return NULL;
    case VOP_ROUTE: if (in_region) return "ROUTE in a region"; REQ(0); REQ(1); REQ(2); F32(1); F32(2);
                    if (R[in->o[0]].dtype != VZX_I32) return "ROUTE ids must be i32";
                    if (in->imm[0] == 0 || (int)in->imm[0] != rt->topk || R[in->o[2]].cols > 256 || in->imm[0] > R[in->o[2]].cols ||
                        R[in->o[0]].cols != in->imm[0] || R[in->o[1]].cols != in->imm[0]) return "routing geometry";
                    return NULL;
    case VOP_DSP: if (in_region) return "nested dispatch";
                  for (int k = 0; k < 6; k++) REQ(k);
                  F32(0); F32(1); F32(3); F32(4); F32(5);
                  if (R[in->o[2]].dtype != VZX_I32) return "dispatch ids must be i32";
                  if (!is_region_reg(&R[in->o[4]]) || !is_region_reg(&R[in->o[5]])) return "dispatch region registers";
                  if ((int)R[in->o[2]].cols != rt->topk || (int)R[in->o[3]].cols != rt->topk) return "dispatch routing columns";
                  if (R[in->o[4]].cols != R[in->o[1]].cols || R[in->o[5]].cols != R[in->o[0]].cols) return "dispatch region shapes";
                  if (in->imm[0] >= rt->h.n_weights || rt->w[in->imm[0]].kind != 1) return "dispatch expert set";
                  if ((uint64_t)in->imm[1] + in->imm[2] > rt->h.n_insts) return "dispatch region outside the program";
                  return NULL;
    case VOP_BIAS: REQ(0); F32(0); return check_weight(rt, NULL, in->imm[0], in_region);
    case VOP_PF: if (in_region) return "PF in a region"; REQ(0); F32(0); return NULL;
    case VOP_LATT: {
        if (in_region) return "LATT in a region";
        REQ(0); REQ(1); REQ(2); REQ(3); F32(0); F32(1); F32(2); F32(3); SAME(1, 2);
        const uint32_t H = in->imm[1], dk = in->imm[2] & 0xFFFF, dv = in->imm[2] >> 16;
        if (in->imm[0] >= VZX_MAX_LAYERS || !H || !dk || !dv || H > 1024 || in->imm[3] > 1) return "linear attention geometry";
        if ((uint64_t)H * dk != R[in->o[1]].cols || (uint64_t)H * dv != R[in->o[3]].cols || R[in->o[0]].cols != R[in->o[3]].cols) return "linear attention shapes";
        if ((uint64_t)H * dk * dv > (64u << 20)) return "linear attention state too large";
        if (R[in->o[0]].rows != R[in->o[1]].rows || R[in->o[3]].rows != R[in->o[1]].rows) return "linear attention rows";
        if (in->o[4] != 0xFFFF) { REQ(4); F32(4); SAME(4, 1); }
        if (in->imm[3] == 1 && in->o[5] == 0xFFFF) return "delta rule needs beta";
        if (in->o[5] != 0xFFFF) { REQ(5); F32(5); if (R[in->o[5]].cols != H || R[in->o[5]].rows != R[in->o[1]].rows) return "beta shape"; }
        return NULL;
    }
    case VOP_MLA: {
        if (in_region) return "MLA in a region";
        REQ(0); REQ(1); REQ(2); F32(0); F32(1); F32(2);
        const uint32_t H = in->imm[1] & 0xFFFF, dv = in->imm[1] >> 16, dn = in->imm[2] & 0xFFFF, dr = in->imm[2] >> 16;
        if (in->imm[0] >= VZX_MAX_LAYERS || !H || !dv || !dn) return "MLA geometry";
        if ((uint64_t)H * (dn + dr) != R[in->o[1]].cols || (uint64_t)H * dv != R[in->o[0]].cols) return "MLA shapes";
        if (R[in->o[2]].cols == 0 || R[in->o[2]].cols > 65535) return "MLA latent width";
        if (R[in->o[0]].rows != R[in->o[1]].rows || R[in->o[2]].rows != R[in->o[1]].rows) return "MLA rows";
        if (dr) { REQ(3); F32(3); if (R[in->o[3]].cols != dr || R[in->o[3]].rows != R[in->o[1]].rows) return "MLA rope key shape"; }
        else if (in->o[3] != 0xFFFF) return "MLA rope key without rope dims";
        const char *e = check_weight(rt, NULL, in->imm[3] & 0xFFFF, 0);
        return e ? e : check_weight(rt, NULL, in->imm[3] >> 16, 0);
    }
    case VOP_SATT: {
        if (in_region) return "SATT in a region";
        for (int k = 0; k < 5; k++) { REQ(k); F32(k); }
        SAME(0, 1);
        const uint32_t nh = in->imm[1] & 0xFFFF, nkv = in->imm[1] >> 16, hd = in->imm[2] & 0xFFFF, dI = in->imm[2] >> 16;
        const uint32_t topk = in->imm[3] & 0xFFFF, HI = in->imm[3] >> 16;
        if (in->imm[0] >= VZX_MAX_LAYERS || !nh || !nkv || nh % nkv || !hd || !dI || !topk || !HI) return "sparse attention geometry";
        if ((uint64_t)nh * hd != R[in->o[1]].cols || (uint64_t)HI * dI != R[in->o[2]].cols || R[in->o[3]].cols != HI ||
            R[in->o[4]].cols != dI) return "sparse attention shapes";
        for (int k = 2; k < 5; k++) if (R[in->o[k]].rows != R[in->o[1]].rows) return "sparse attention rows";
        return NULL;
    }
    case VOP_SROUTE: {
        if (in_region) return "SROUTE in a region";
        REQ(0); REQ(1); REQ(2); F32(1); F32(2);
        if (R[in->o[0]].dtype != VZX_I32) return "SROUTE ids must be i32";
        const uint32_t ng = in->imm[3] & 0xFF, tg = (in->imm[3] >> 8) & 0xFF, E = R[in->o[2]].cols;
        if (in->imm[0] == 0 || (int)in->imm[0] != rt->topk || E > 4096 || in->imm[0] > E ||
            R[in->o[0]].cols != in->imm[0] || R[in->o[1]].cols != in->imm[0] || (in->imm[3] >> 17)) return "sigmoid routing geometry";
        if (ng > 1 && (E % ng || !tg || tg > ng || E / ng < 2 || in->imm[0] > tg * (E / ng))) return "sigmoid routing groups";
        return in->imm[1] == 0xFFFFFFFFu ? NULL : check_weight(rt, NULL, in->imm[1], 0);
    }
    default: return "unknown opcode";
    }
#undef REQ
#undef F32
#undef SAME
}

static const char *validate_insts(const vz_rt *rt, uint32_t *bad) {
    const vzx_header *h = &rt->h;
    uint32_t end = h->n_insts;
    for (uint32_t i = 0; i < h->n_insts; i++) if (rt->ins[i].op == VOP_END) { end = i; break; }
    if (end == h->n_insts) { *bad = 0; return "the main program has no END"; }
    for (uint32_t i = 0; i < h->n_insts; i++) {
        const vzx_inst *in = &rt->ins[i];
        *bad = i;
        if (in->op >= VOP_N) return "unknown opcode";
        if (in->op == VOP_PF && h->version < 1) return "v1 opcode in a v0 program";
        if (in->op >= VOP_LATT && h->version < 2) return "v2 opcode in a v0/v1 program";
        const int in_region = i > end;
        const char *e = check_inst(rt, in, in_region);
        if (e) return e;
        if (in->op == VOP_DSP && (in->imm[1] <= end || in->imm[2] == 0)) return "dispatch region must follow END and be non-empty";
    }
    return NULL;
}

/* ----------------------------------------------------------------------------------------------- load */
vz_rt *vz_rt_load(const char *path, vz_llm *model, int max_t, int max_seq) {
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(g_err, sizeof g_err, "cannot open %s", path); return NULL; }
    vz_rt *rt = calloc(1, sizeof *rt);
    rt->max_t = max_t; rt->max_seq = max_seq;
    if (fread(&rt->h, sizeof rt->h, 1, f) != 1 || rt->h.magic != VZX_MAGIC || rt->h.version > VZX_VERSION_MAX) {
        snprintf(g_err, sizeof g_err, "%s: not a VZX program of version 0..%d", path, VZX_VERSION_MAX); fclose(f); free(rt); return NULL;
    }
    const vzx_header *h = &rt->h;
    /* phase 17 hardening: bound every count before allocating, and check the file holds exactly what they announce */
    {
        fseek(f, 0, SEEK_END);
        const long fsz = ftell(f);
        fseek(f, sizeof rt->h, SEEK_SET);
        const double need = (double)sizeof(vzx_header) + h->n_str_bytes + (double)h->n_regs * sizeof(vzx_reg) +
                            (double)h->n_weights * sizeof(vzx_weight) + (double)h->n_insts * sizeof(vzx_inst);
        const char *why = h->n_regs == 0 || h->n_regs > 65534 ? "register count" : h->n_insts == 0 || h->n_insts > (1u << 22) ? "instruction count" :
                          h->n_weights > (1u << 20) ? "weight count" : h->n_str_bytes > (1u << 26) ? "string table size" :
                          h->topk > 256 ? "top-k" : h->in_reg >= h->n_regs || h->out_reg >= h->n_regs ? "input/output register" :
                          need != (double)fsz ? "file size does not match the header" : NULL;
        if (why) { snprintf(g_err, sizeof g_err, "%s: invalid VZX header (%s)", path, why); fclose(f); free(rt); return NULL; }
    }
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
    {
        const char *why = validate_tables(rt, ws);
        if (why) { snprintf(g_err, sizeof g_err, "%s: invalid program: %s", path, why); free(ws); vz_rt_close(rt); return NULL; }
    }
    /* bind weights by name from the VZM model: RAM model -> pointers now; streaming model -> tensor index + layer,
     * resolved at execution time inside the layer the engine's streaming machinery provides */
    const vzm_header *mh = vz_llm_header(model);
    rt->m = model; rt->n_mlayers = (int)mh->n_layers; rt->cur_layer = -1;
    rt->w = calloc(h->n_weights + 1, sizeof(rt_weight));
    for (uint32_t i = 0; i < h->n_weights; i++) {
        rt_weight *w = &rt->w[i];
        w->kind = (int)ws[i].kind; w->layer = ws[i].layer; w->tlayer = -1;
        if (ws[i].name >= h->n_str_bytes) ok = 0;
        if (!ok) break;
        const char *nm0 = rt->str + ws[i].name;
        if (w->kind == 0) {
            const int rc = vz_llm_tensor(model, nm0, &w->t);
            if (rc == -2) {                                /* streaming model */
                rt->stream = 1;
                w->idx = vz_llm_tensor_index(model, nm0);
                w->tlayer = vz_llm_tensor_layer(model, w->idx);
                if (w->tlayer < 0) {
                    const int g = vz_llm_global_tensor(model, w->idx, &w->t);
                    if (g == -4) w->rows_only = 1;
                    else if (g) { snprintf(g_err, sizeof g_err, "global weight '%s' is not resident (code %d)", nm0, g); ok = 0; break; }
                }
            } else if (rc) {
                snprintf(g_err, sizeof g_err, "weight '%s' not found in the model", nm0);
                ok = 0; break;
            } else {                                       /* RAM model: layer kept for traces/statistics */
                w->idx = vz_llm_tensor_index(model, nm0);
                w->tlayer = vz_llm_tensor_layer(model, w->idx);
            }
        } else {
            w->n_suffix = (int)ws[i].n_suffix; w->n_exp = (int)mh->n_experts;
            if (w->n_suffix < 1 || w->n_suffix > 4 || !w->n_exp) { snprintf(g_err, sizeof g_err, "bad expert set"); ok = 0; break; }
            char nm[160];
            snprintf(nm, sizeof nm, nm0, 0);
            strncat(nm, rt->str + ws[i].suffix[0], sizeof nm - strlen(nm) - 1);
            vz_tensor probe;
            if (vz_llm_tensor(model, nm, &probe) == -2) {    /* streaming model: experts come from the expert cache */
                rt->stream = 1;
                static const char *std3[3] = {"w_gate", "w_up", "w_down"};
                for (int s = 0; s < w->n_suffix && ok; s++)
                    if (w->n_suffix != 3 || strcmp(rt->str + ws[i].suffix[s], std3[s])) ok = 0;
                if (!ok) { snprintf(g_err, sizeof g_err, "streamed expert sets must be <w_gate, w_up, w_down>"); break; }
                continue;
            }
            w->et = calloc((size_t)w->n_exp * w->n_suffix, sizeof(vz_tensor));
            for (int e = 0; e < w->n_exp && ok; e++)
                for (int s = 0; s < w->n_suffix; s++) {
                    snprintf(nm, sizeof nm, nm0, e);
                    strncat(nm, rt->str + ws[i].suffix[s], sizeof nm - strlen(nm) - 1);
                    if (vz_llm_tensor(model, nm, &w->et[e * w->n_suffix + s])) {
                        snprintf(g_err, sizeof g_err, "expert weight '%s' not found", nm); ok = 0; break;
                    }
                }
        }
    }
    free(ws);
    if (!ok) { vz_rt_close(rt); return NULL; }
    /* validate every instruction (operands, dtypes, shapes, weights, regions) */
    {
        uint32_t bad_pc = 0;
        const char *why = validate_insts(rt, &bad_pc);
        if (why) { snprintf(g_err, sizeof g_err, "instruction %u: %s", bad_pc, why); vz_rt_close(rt); return NULL; }
        for (uint32_t i = 0; i < h->n_insts; i++)
            /* KV slots for every layer a KVW writes OR an ATT reads (S8, libFuzzer: an ATT on a layer above every KVW
             * read past kv_k[]); an ATT on a layer without written KV is refused at run time (err 6) */
            if ((rt->ins[i].op == VOP_KVW || rt->ins[i].op == VOP_ATT || rt->ins[i].op == VOP_LATT || rt->ins[i].op == VOP_MLA ||
                 rt->ins[i].op == VOP_SATT) && (int)rt->ins[i].imm[0] + 1 > rt->n_layers)
                rt->n_layers = (int)rt->ins[i].imm[0] + 1;
    }
    /* streaming: which layer's weights each main-program instruction needs; layers must be visited in order */
    rt->inst_layer = malloc(sizeof(int) * (h->n_insts + 1));
    int last = -1;
    for (uint32_t i = 0; i < h->n_insts; i++) {
        const vzx_inst *in = &rt->ins[i];
        int l = -1;
        uint32_t wi = 0xFFFFFFFFu;
        if (in->op == VOP_EMB || in->op == VOP_QMV || in->op == VOP_BIAS || (in->op == VOP_NORM && in->imm[0] != 0xFFFFFFFFu)) wi = in->imm[0];
        if (in->op == VOP_DSP && in->imm[0] < h->n_weights) l = rt->w[in->imm[0]].layer;
        else if (wi != 0xFFFFFFFFu && !(wi & VZX_W_EXPERT) && wi < h->n_weights) l = rt->w[wi].tlayer;
        rt->inst_layer[i] = l;
        if (in->op == VOP_END) last = -2;
        if (rt->stream && last != -2 && l >= 0) {
            if (l < last) {
                snprintf(g_err, sizeof g_err, "streaming execution needs layers in order: instruction %u uses layer %d after layer %d", i, l, last);
                vz_rt_close(rt); return NULL;
            }
            last = l;
        }
    }
    /* S8 (found by libFuzzer: a program asked for a 4.3 GB register): the memory a program can make the runtime
     * allocate is bounded before anything is allocated. Registers + the worst-case region arena (T * top-k rows) must
     * fit VZ_RT_REG_LIMIT_MB (default 2048; the shipped programs need <= 0.33 GB at max_t = 512), and the KV width
     * of every KVW must be the model's n_kv * head_dim (the KV cache is max_seq rows of it per layer). */
    {
        double need = 0, region_row = 0;
        for (uint32_t r = 0; r < h->n_regs; r++) {
            if (is_region_reg(&rt->regs[r])) region_row += rt->regs[r].cols;
            else need += (double)rows_cap(rt, &rt->regs[r]) * rt->regs[r].cols * 4;
        }
        need += region_row * rt->max_t * rt->topk * 4;
        for (uint32_t i = 0; i < h->n_insts; i++) {          /* S4: per-layer state / caches of the v2 opcodes */
            const vzx_inst *q = &rt->ins[i];
            if (q->op == VOP_LATT) need += 4.0 * q->imm[1] * (q->imm[2] & 0xFFFF) * (q->imm[2] >> 16);
            if (q->op == VOP_MLA) need += 4.0 * rt->max_seq * (rt->regs[q->o[2]].cols + (q->imm[2] >> 16));
            if (q->op == VOP_SATT) need += 4.0 * rt->max_seq * (q->imm[2] >> 16);
        }
        const char *lim_s = getenv("VZ_RT_REG_LIMIT_MB");
        const double lim = (lim_s && atof(lim_s) > 0 ? atof(lim_s) : 2048.0) * 1048576.0;
        const uint32_t kvd = mh->n_kv * mh->head_dim;
        for (uint32_t i = 0; i < h->n_insts; i++)
            if (rt->ins[i].op == VOP_KVW && rt->regs[rt->ins[i].o[1]].cols != kvd) {
                snprintf(g_err, sizeof g_err, "%s: invalid program: KV write width %u != model n_kv x head_dim %u",
                         path, rt->regs[rt->ins[i].o[1]].cols, kvd);
                vz_rt_close(rt); return NULL;
            }
        if (need > lim) {
            snprintf(g_err, sizeof g_err, "%s: refused: registers need %.0f MiB > limit %.0f MiB (VZ_RT_REG_LIMIT_MB)",
                     path, need / 1048576.0, lim / 1048576.0);
            vz_rt_close(rt); return NULL;
        }
    }
    /* register storage (region registers are allocated per expert at dispatch time) */
    rt->buf = calloc(h->n_regs, sizeof(void *));
    rt->cap = calloc(h->n_regs, sizeof(size_t));
    rt->kv_k = calloc(rt->n_layers + 1, sizeof(float *)); rt->kv_v = calloc(rt->n_layers + 1, sizeof(float *));
    rt->kv_dim = calloc(rt->n_layers + 1, sizeof(int));
    rt->lin_S = calloc(rt->n_layers + 1, sizeof(float *)); rt->lin_pos = calloc(rt->n_layers + 1, sizeof(int));
    rt->lin_n = calloc(rt->n_layers + 1, sizeof(size_t));
    rt->mla_c = calloc(rt->n_layers + 1, sizeof(float *)); rt->mla_r = calloc(rt->n_layers + 1, sizeof(float *));
    rt->mla_dims = calloc(rt->n_layers + 1, sizeof(uint32_t));
    rt->ik = calloc(rt->n_layers + 1, sizeof(float *)); rt->ik_dim = calloc(rt->n_layers + 1, sizeof(int));
    if (!rt->buf || !rt->cap || !rt->kv_k || !rt->kv_v || !rt->kv_dim) {
        snprintf(g_err, sizeof g_err, "%s: out of memory", path); vz_rt_close(rt); return NULL;
    }
    for (uint32_t r = 0; r < h->n_regs; r++) {
        if (is_region_reg(&rt->regs[r])) continue;
        rt->cap[r] = rows_cap(rt, &rt->regs[r]) * rt->regs[r].cols;
        rt->buf[r] = calloc(rt->cap[r] ? rt->cap[r] : 1, 4);
        if (!rt->buf[r]) { snprintf(g_err, sizeof g_err, "%s: out of memory for register %u", path, r); vz_rt_close(rt); return NULL; }
        rt->st[16] += (double)rt->cap[r] * 4;
    }
    return rt;
}

void vz_rt_close(vz_rt *rt) {
    if (!rt) return;
    if (rt->buf) for (uint32_t r = 0; r < rt->h.n_regs; r++) free(rt->buf[r]);
    if (rt->w) for (uint32_t i = 0; i < rt->h.n_weights; i++) free(rt->w[i].et);
    for (int l = 0; l < rt->n_layers && rt->kv_k; l++) { free(rt->kv_k[l]); free(rt->kv_v[l]); }
    for (int l = 0; l < rt->n_layers; l++) {
        if (rt->lin_S) free(rt->lin_S[l]);
        if (rt->mla_c) { free(rt->mla_c[l]); free(rt->mla_r[l]); }
        if (rt->ik) free(rt->ik[l]);
    }
    free(rt->lin_S); free(rt->lin_pos); free(rt->lin_n); free(rt->mla_c); free(rt->mla_r); free(rt->mla_dims);
    free(rt->ik); free(rt->ik_dim);
    free(rt->kv_k); free(rt->kv_v); free(rt->kv_dim); free(rt->inst_layer); free(rt->tr);
    free(rt->buf); free(rt->cap); free(rt->w); free(rt->str); free(rt->regs); free(rt->ins); free(rt);
}

int vz_rt_set_kv_mode(vz_rt *rt, int engine_kv) {
    if (engine_kv) {
        const vzm_header *h = vz_llm_header(rt->m);
        for (uint32_t i = 0; i < rt->h.n_insts; i++)        /* the engine's KV has the model's head layout */
            if (rt->ins[i].op == VOP_ATT && ((int)rt->ins[i].imm[1] != (int)h->n_heads || (int)rt->ins[i].imm[2] != (int)h->n_kv ||
                                             (int)rt->ins[i].imm[3] != (int)h->head_dim)) return -1;
    }
    rt->kv_engine = engine_kv != 0;
    return 0;
}

int vz_rt_backend_info(int backend, char *name, int name_len, uint32_t *caps, int *available) {
    const char *nm = backend == VZ_BK_CPU ? "cpu-reference" : backend == VZ_BK_NDP ? "ndp-emulated" :
                     backend == VZ_BK_FPGA ? "fpga" : NULL;
    if (!nm) return -1;
    if (name && name_len > 0) { strncpy(name, nm, name_len - 1); name[name_len - 1] = 0; }
    if (caps) *caps = backend == VZ_BK_CPU ? ((1u << VOP_N) - 1) : backend == VZ_BK_NDP ? (1u << VOP_DSP) :
                      (1u << VOP_QMV);                              /* FPGA (H1.6): Q4 VQMV; everything else -> CPU */
    /* NDP needs a device process; FPGA needs a real board + driver (vz_fdev_discover: none here; the MOCK model is
     * never reported as available hardware) */
    if (available) *available = backend == VZ_BK_CPU || backend == VZ_BK_NDP || (backend == VZ_BK_FPGA && vz_fdev_discover(NULL, 0) > 0);
    return 0;
}

int vz_rt_trace_enable(vz_rt *rt, int capacity) {
    free(rt->tr); rt->tr = NULL; rt->tr_cap = 0; rt->tr_n = 0;
    if (capacity <= 0) return 0;
    rt->tr = calloc((size_t)capacity, sizeof(vz_trace_rec));
    if (!rt->tr) return -1;
    rt->tr_cap = capacity;
    return 0;
}

int vz_rt_trace_read(vz_rt *rt, vz_trace_rec *out, int max) {
    const int n = rt->tr_n < rt->tr_cap ? rt->tr_n : rt->tr_cap;
    if (out) memcpy(out, rt->tr, sizeof(vz_trace_rec) * (size_t)(n < max ? n : max));
    return n;
}

static int64_t tensor_bytes(const vz_tensor *W) {
    const int64_t mk = (int64_t)W->M * (W->K ? W->K : 1), g = W->K ? (int64_t)W->M * (W->K / 64) : 0;
    if (W->dtype == VZ_DT_MXFP4) return mk / 2 + (W->K ? (int64_t)W->M * (W->K / VZ_MX_BLOCK) : 0);
    return W->dtype == VZ_DT_F32 ? mk * 4 : W->dtype == VZ_DT_Q8 ? mk + 4 * g : mk / 2 + 4 * g;
}

int vz_rt_set_backend(vz_rt *rt, int backend, void *ndp, int par) {
    /* VZ_BK_FPGA: `ndp` is a vz_fdev* (vz_fdev_open); without one the backend is refused exactly as before */
    if (backend == VZ_BK_FPGA && !ndp) { snprintf(rt->err, sizeof rt->err, "FPGA backend not available: no FPGA device or driver on this machine"); return -2; }
    if (backend == VZ_BK_NDP && !ndp) return -1;
    if (backend < VZ_BK_CPU || backend > VZ_BK_FPGA) return -1;
    rt->backend = backend; rt->par = par;
    rt->ndp  = backend == VZ_BK_NDP ? ndp : NULL;
    rt->fdev = backend == VZ_BK_FPGA ? (vz_fdev *)ndp : NULL;
    if (!rt->fpga_timeout_ms) rt->fpga_timeout_ms = 2000;
    return 0;
}

/* ----------------------------------------------------------------------------------------------- execution */
typedef struct {
    vz_rt *rt;
    void **buf;                        /* register -> data for this context */
    int N, expert;                     /* region context */
    const vz_tensor *et;               /* region context, streaming model: the current expert's tensors */
    vz_tensor tmp;                     /* a layer tensor resolved inside the acquired layer */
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

static const vz_tensor *weight_of(rt_ctx *c, uint32_t imm, int *err) {
    vz_rt *rt = c->rt;
    if (imm & VZX_W_EXPERT) {
        if (c->expert < 0) { *err = 1; return NULL; }
        const uint32_t set = (imm >> 4) & 0x7FF, s = imm & 0xF;
        if (set >= rt->h.n_weights || rt->w[set].kind != 1 || (int)s >= rt->w[set].n_suffix) { *err = 1; return NULL; }
        if (c->et) return &c->et[s];
        return &rt->w[set].et[c->expert * rt->w[set].n_suffix + s];
    }
    if (imm >= rt->h.n_weights || rt->w[imm].kind != 0) { *err = 1; return NULL; }
    const rt_weight *w = &rt->w[imm];
    if (rt->stream && w->tlayer >= 0) {                    /* inside the layer acquired from the engine */
        if (w->tlayer != rt->cur_layer || vz_llm_tensor_at(rt->m, w->idx, rt->cur_base, &c->tmp)) { *err = 12; return NULL; }
        return &c->tmp;
    }
    if (w->rows_only) { *err = 13; return NULL; }       /* embedding not resident: only VEMB may use it */
    return &w->t;
}

/* streaming: make layer l the acquired one. Streamed layers form a fixed cyclic sequence in the engine's read-ahead
 * ring, so layers the program does not use are acquired and released too (the engine reads them; counted). */
static int stream_goto(vz_rt *rt, int l) {
    if (rt->cur_layer == l) return 0;
    if (rt->cur_layer >= 0) { vz_llm_layer_release(rt->m, rt->cur_layer); rt->next_layer = rt->cur_layer + 1; rt->cur_layer = -1; }
    while (rt->next_layer != l && rt->next_layer < rt->n_mlayers) {
        const uint8_t *b = vz_llm_layer_acquire(rt->m, rt->next_layer);
        if (!b) return -1;
        vz_llm_layer_release(rt->m, rt->next_layer);
        rt->st[23] += 1;
        rt->next_layer++;
    }
    if (l < 0) return 0;
    rt->cur_base = vz_llm_layer_acquire(rt->m, l);
    if (!rt->cur_base) return -1;
    rt->cur_layer = l;
    return 0;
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
    const vz_tensor *ets;              /* streaming: [nneed][3] tensors of the acquired experts (NULL: RAM table) */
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
    rt_ctx cc = {rt, b, n, j->needed[ci], j->ets ? j->ets + 3 * ci : NULL, {0}};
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
    if (rt->stream) vz_llm_prefetch_observe(rt->m, rt->w[set].layer, sel, T);   /* prediction scoring, as moe_block */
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
    if (!arena) { snprintf(rt->err, sizeof rt->err, "out of memory for the dispatch region"); rc = -23; }
    /* expert-parallel up to par_t tokens (VZ_RT_PAR_T; default 128 since phase 10D — vz_llm uses 16); results identical either way */
    static int par_t = -1;
    if (par_t < 0) par_t = getenv("VZ_RT_PAR_T") ? atoi(getenv("VZ_RT_PAR_T")) : 128;
    const int par = rt->par && T <= par_t && nneed > 1;
    /* serial: each region's kernels use all threads (row-parallel), as vz_llm with expert-parallel off.
     * parallel: one expert per thread with single-threaded kernels (nested regions are serialised). Note that an
     * OpenMP "parallel if(0)" region would still make the kernels nested -> single-threaded, so the serial path
     * must not open a parallel region at all. */
    region_job job = {c, in, arena, per_row, st0, tok, needed, xn, d, nregs, r0, rn, NULL};
    /* streaming model: experts come from the engine's expert cache, in chunks of at most the layer's partition
     * size (as vz_llm's moe_block); every chunk is computed before the next one may evict it */
    const int l = rt->w[set].layer;
    const int chunk = rt->stream ? vz_llm_expert_chunk(rt->m, l) : nneed;
    vz_tensor *ets = rt->stream ? malloc(sizeof(vz_tensor) * 3 * (nneed ? nneed : 1)) : NULL;
    job.ets = ets;
    for (int c0 = 0; c0 < nneed && !rc; c0 += chunk > 0 ? chunk : nneed) {
        const int nc = nneed - c0 < chunk || chunk <= 0 ? nneed - c0 : chunk;
        if (rt->stream) {
            const uint8_t *bufs[256];
            if (chunk <= 0 || vz_llm_experts_acquire(rt->m, l, needed + c0, nc, bufs)) { rc = -14; break; }
            for (int i = 0; i < nc && !rc; i++)
                if (vz_llm_expert_tensors(rt->m, l, needed[c0 + i], bufs[i], 0, ets + 3 * (c0 + i))) rc = -15;
            if (rc) break;
        }
        if (par && nc > 1) {
            #pragma omp parallel for schedule(dynamic, 1)
            for (int ci = c0; ci < c0 + nc; ci++) { const int r = region_one(&job, ci); if (r) rc = r; }
        } else {
            for (int ci = c0; ci < c0 + nc && !rc; ci++) rc = region_one(&job, ci);
        }
    }
    free(ets);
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
        if (rt->stream && !in_region && rt->inst_layer[pc] >= 0 && rt->inst_layer[pc] != rt->cur_layer) {
            const double ts = now();
            if (stream_goto(rt, rt->inst_layer[pc])) {
                const char *e = vz_llm_last_error(rt->m);
                snprintf(rt->err, sizeof rt->err, "instruction %u: layer %d unavailable: %s", pc, rt->inst_layer[pc], e ? e : "I/O error");
                return -20;
            }
            rt->st[24] += now() - ts;
        }
        switch (in->op) {
        case VOP_END: return 0;
        case VOP_EMB: {
            if (rt->stream && in->imm[0] < rt->h.n_weights && rt->w[in->imm[0]].rows_only) {
                const int n = nrows(c, &rt->regs[in->o[1]]);
                if ((int)rt->regs[in->o[0]].cols != (int)vz_llm_header(rt->m)->d_model) { err = 3; break; }
                if (vz_llm_embed_rows(rt->m, B[in->o[1]], n, B[in->o[0]])) err = 2;
                break;
            }
            const vz_tensor *W = weight_of(c, in->imm[0], &err);
            if (err) break;
            const int32_t *ids = B[in->o[1]];
            const int n = nrows(c, &rt->regs[in->o[1]]), K = W->K;
            if (K <= 0 || (int)rt->regs[in->o[0]].cols != K) { err = 3; break; }
            float *y = B[in->o[0]];
            for (int t = 0; t < n; t++) if (ids[t] < 0 || ids[t] >= W->M) err = 2;
            if (err) break;
            #pragma omp parallel for schedule(static) if (n >= 8)
            for (int t = 0; t < n; t++) vz_dequant_row(W, ids[t], y + (size_t)t * K);
            break;
        }
        case VOP_NORM: {
            const int cols = (int)rt->regs[in->o[1]].cols, n = nrows(c, &rt->regs[in->o[1]]);
            const float *x = B[in->o[1]];
            float *y = B[in->o[0]];
            const vz_tensor *W = in->imm[0] == 0xFFFFFFFFu ? NULL : weight_of(c, in->imm[0], &err);
            if (err) break;
            if (W && (W->dtype != VZ_DT_F32 || W->K != 0 || W->M != cols)) { err = 3; break; }
            const double eps = imm_double(in, 2);
            #pragma omp parallel for schedule(static) if (n >= PAR_ROWS)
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
            if (rt->backend == VZ_BK_FPGA && rt->fdev && W->dtype == VZ_DT_Q4) {
                /* H1.6: one device QMV per row; any device error -> this row on the CPU reference (fallback) */
                for (int t = 0; t < n; t++) {
                    const float *xt = (const float *)B[in->o[1]] + (size_t)(r0 + t) * W->K;
                    float *yt = (float *)B[in->o[0]] + (size_t)t * W->M;
                    const int frc = vz_fdev_qmv(rt->fdev, W, xt, yt, rt->fpga_timeout_ms);
                    if (frc == 0) rt->fpga_rows++;
                    else { vz_matmul(W, xt, 1, yt); if (frc == VZ_FDEV_EUNSUP) rt->fpga_cpu++; else rt->fpga_fallback++; }
                }
            } else
                vz_matmul(W, (const float *)B[in->o[1]] + (size_t)r0 * W->K, n, B[in->o[0]]);
            break;
        }
        case VOP_MAP: {
            const vzx_reg *ra = &rt->regs[in->o[0]];
            const size_t n = (size_t)nrows(c, ra) * ra->cols;
            float *y = B[in->o[0]];
            const float *a = B[in->o[1]], *b = in->o[2] != 0xFFFF ? B[in->o[2]] : NULL;
            const int pe = n >= PAR_ELEMS;
            switch (in->imm[0]) {
            case VMAP_ADD:
                #pragma omp parallel for schedule(static) if (pe)
                for (size_t i = 0; i < n; i++) y[i] = a[i] + b[i];
                break;
            case VMAP_MUL:
                #pragma omp parallel for schedule(static) if (pe)
                for (size_t i = 0; i < n; i++) y[i] = a[i] * b[i];
                break;
            case VMAP_COPY: if (y != a) memcpy(y, a, n * 4); break;
            case VMAP_SILU_MUL:
                #pragma omp parallel for schedule(static) if (pe)
                for (size_t i = 0; i < n; i++) { float v = a[i]; y[i] = v / (1.f + expf(-v)) * b[i]; }
                break;
            case VMAP_SILU:
                #pragma omp parallel for schedule(static) if (pe)
                for (size_t i = 0; i < n; i++) { float v = a[i]; y[i] = v / (1.f + expf(-v)); }
                break;
            default: err = 4;
            }
            break;
        }
        case VOP_CLIP: {
            const vzx_reg *ra = &rt->regs[in->o[0]];
            const size_t n = (size_t)nrows(c, ra) * ra->cols;
            float cc; memcpy(&cc, &in->imm[0], 4);
            float *y = B[in->o[0]];
            #pragma omp parallel for schedule(static) if (n >= PAR_ELEMS)
            for (size_t i = 0; i < n; i++) y[i] = y[i] < -cc ? -cc : y[i] > cc ? cc : y[i];
            break;
        }
        case VOP_ROPE: {
            const vzx_reg *ra = &rt->regs[in->o[0]];
            const int n = nrows(c, ra), cols = (int)ra->cols;
            float *y = B[in->o[0]];
            const double theta = imm_double(in, 2);
            #pragma omp parallel for schedule(static) if (n >= PAR_ROWS)
            for (int t = 0; t < n; t++) vz_rope(y + (size_t)t * cols, (int)in->imm[0], (int)in->imm[1], rt->pos + t, theta);
            break;
        }
        case VOP_KVW: {
            const int l = (int)in->imm[0], kvd = (int)rt->regs[in->o[1]].cols, n = nrows(c, &rt->regs[in->o[1]]);
            if (rt->kv_engine) {
                const int r = vz_llm_kv_write(rt->m, l, rt->pos, n, B[in->o[1]], B[in->o[2]]);
                if (r) { const char *e = vz_llm_last_error(rt->m); snprintf(rt->err, sizeof rt->err, "KV write refused: %s", e ? e : "?"); return r == -5 ? -21 : -22; }
                break;
            }
            if (!rt->kv_k[l]) {
                rt->kv_k[l] = calloc((size_t)rt->max_seq * kvd, 4); rt->kv_v[l] = calloc((size_t)rt->max_seq * kvd, 4);
                if (!rt->kv_k[l] || !rt->kv_v[l]) { free(rt->kv_k[l]); free(rt->kv_v[l]); rt->kv_k[l] = rt->kv_v[l] = NULL; err = 5; break; }
                rt->kv_dim[l] = kvd; rt->st[17] += 2.0 * rt->max_seq * kvd * 4;
            }
            if (rt->pos + n > rt->max_seq || kvd != rt->kv_dim[l]) { err = 5; break; }
            memcpy(rt->kv_k[l] + (size_t)rt->pos * kvd, B[in->o[1]], sizeof(float) * (size_t)n * kvd);
            memcpy(rt->kv_v[l] + (size_t)rt->pos * kvd, B[in->o[2]], sizeof(float) * (size_t)n * kvd);
            break;
        }
        case VOP_ATT: {
            const int l = (int)in->imm[0], nh = (int)in->imm[1], nkv = (int)in->imm[2], hd = (int)in->imm[3];
            if (rt->kv_engine) {
                if (vz_llm_attention(rt->m, l, B[in->o[1]], nrows(c, &rt->regs[in->o[1]]), rt->pos, B[in->o[0]])) err = 6;
                break;
            }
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
            #pragma omp parallel for schedule(static) if (T >= 8)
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
        case VOP_PF:                                       /* VZX v1: hint only */
            if (rt->stream && !in_region && rt->T == 1)
                rt->st[25] += vz_llm_prefetch_hint(rt->m, (int)in->imm[0], B[in->o[0]], rt->T);
            break;
        case VOP_DSP:
            if (in_region) { err = 8; break; }
            err = op_dsp(c, in);
            break;
        case VOP_LATT: {                                   /* S4 */
            const int l = (int)in->imm[0], H = (int)in->imm[1], dk = (int)(in->imm[2] & 0xFFFF), dv = (int)(in->imm[2] >> 16);
            const int T = nrows(c, &rt->regs[in->o[1]]);
            const size_t n = (size_t)H * dk * dv;
            if (!rt->lin_S || !rt->lin_S[l]) {
                if (!rt->lin_S) { err = 10; break; }
                rt->lin_S[l] = calloc(n, sizeof(float));
                if (!rt->lin_S[l]) { err = 5; break; }
                rt->lin_n[l] = n; rt->st[17] += 4.0 * n;
            }
            if (rt->lin_n[l] != n) { err = 10; break; }
            if (rt->pos == 0) { memset(rt->lin_S[l], 0, n * sizeof(float)); rt->lin_pos[l] = 0; }
            if (rt->lin_pos[l] != rt->pos) {               /* a recurrent state cannot be rewound or skipped */
                snprintf(rt->err, sizeof rt->err, "linear attention layer %d: state is at position %d, run asks %d", l, rt->lin_pos[l], rt->pos);
                return -24;
            }
            const int r = vz_linattn(H, dk, dv, (int)in->imm[3], rt->lin_S[l], B[in->o[1]], B[in->o[2]], B[in->o[3]],
                                     in->o[4] != 0xFFFF ? B[in->o[4]] : NULL, in->o[5] != 0xFFFF ? B[in->o[5]] : NULL, T, B[in->o[0]]);
            if (r) {
                snprintf(rt->err, sizeof rt->err, "linear attention layer %d: %s", l, r == -3 ? "state not finite" : "kernel error");
                memset(rt->lin_S[l], 0, n * sizeof(float)); rt->lin_pos[l] = -1;
                return -25;
            }
            rt->lin_pos[l] = rt->pos + T;
            break;
        }
        case VOP_MLA: {
            const int l = (int)in->imm[0], H = (int)(in->imm[1] & 0xFFFF), dv = (int)(in->imm[1] >> 16);
            const int dn = (int)(in->imm[2] & 0xFFFF), dr = (int)(in->imm[2] >> 16), r = (int)rt->regs[in->o[2]].cols;
            const int T = nrows(c, &rt->regs[in->o[1]]);
            const vz_tensor *Wk = weight_of(c, in->imm[3] & 0xFFFF, &err);
            if (err) break;
            const vz_tensor *Wv = weight_of(c, in->imm[3] >> 16, &err);
            if (err) break;
            if (Wk->dtype != VZ_DT_F32 || Wv->dtype != VZ_DT_F32 || Wk->M != H * dn || Wk->K != r || Wv->M != H * dv || Wv->K != r) { err = 3; break; }
            const uint32_t dims = (uint32_t)r | (uint32_t)dr << 16;
            if (!rt->mla_c[l]) {
                rt->mla_c[l] = calloc((size_t)rt->max_seq * r, 4);
                rt->mla_r[l] = calloc((size_t)rt->max_seq * (dr ? dr : 1), 4);
                if (!rt->mla_c[l] || !rt->mla_r[l]) { free(rt->mla_c[l]); free(rt->mla_r[l]); rt->mla_c[l] = rt->mla_r[l] = NULL; err = 5; break; }
                rt->mla_dims[l] = dims; rt->st[17] += 4.0 * rt->max_seq * (r + dr);
            }
            if (rt->mla_dims[l] != dims || rt->pos + T > rt->max_seq) { err = 5; break; }
            memcpy(rt->mla_c[l] + (size_t)rt->pos * r, B[in->o[2]], sizeof(float) * (size_t)T * r);
            if (dr) memcpy(rt->mla_r[l] + (size_t)rt->pos * dr, B[in->o[3]], sizeof(float) * (size_t)T * dr);
            if (vz_mla(H, dn, dr, dv, r, B[in->o[1]], rt->mla_c[l], rt->mla_r[l], (const float *)Wk->w, (const float *)Wv->w,
                       rt->pos, T, 1.0f / sqrtf((float)(dn + dr)), B[in->o[0]])) err = 6;
            break;
        }
        case VOP_SATT: {
            const int l = (int)in->imm[0], nh = (int)(in->imm[1] & 0xFFFF), nkv = (int)(in->imm[1] >> 16);
            const int hd = (int)(in->imm[2] & 0xFFFF), dI = (int)(in->imm[2] >> 16), topk = (int)(in->imm[3] & 0xFFFF), HI = (int)(in->imm[3] >> 16);
            const int T = nrows(c, &rt->regs[in->o[1]]);
            if (rt->kv_engine || !rt->kv_k[l] || rt->kv_dim[l] != nkv * hd) { err = 6; break; }
            if (!rt->ik[l]) {
                rt->ik[l] = calloc((size_t)rt->max_seq * dI, 4);
                if (!rt->ik[l]) { err = 5; break; }
                rt->ik_dim[l] = dI; rt->st[17] += 4.0 * rt->max_seq * dI;
            }
            if (rt->ik_dim[l] != dI || rt->pos + T > rt->max_seq) { err = 5; break; }
            memcpy(rt->ik[l] + (size_t)rt->pos * dI, B[in->o[4]], sizeof(float) * (size_t)T * dI);
            int32_t *sel = malloc(sizeof(int32_t) * (size_t)T * topk), *ns = malloc(sizeof(int32_t) * (size_t)(T ? T : 1));
            if (!sel || !ns) { free(sel); free(ns); err = 5; break; }
            if (vz_dsa_select(HI, dI, B[in->o[2]], B[in->o[3]], rt->ik[l], rt->pos, T, topk, sel, ns) ||
                vz_sparse_attend(nh, nkv, hd, B[in->o[1]], rt->kv_k[l], rt->kv_v[l], sel, ns, topk, T, B[in->o[0]])) err = 6;
            free(sel); free(ns);
            break;
        }
        case VOP_SROUTE: {
            const int K = (int)in->imm[0], T = nrows(c, &rt->regs[in->o[2]]), E = (int)rt->regs[in->o[2]].cols;
            const float *bias = NULL;
            if (in->imm[1] != 0xFFFFFFFFu) {
                const vz_tensor *W = weight_of(c, in->imm[1], &err);
                if (err) break;
                if (W->dtype != VZ_DT_F32 || W->K != 0 || W->M != E) { err = 3; break; }
                bias = (const float *)W->w;
            }
            float scale;
            memcpy(&scale, &in->imm[2], 4);
            if (vz_route_sigmoid(T, E, K, B[in->o[2]], bias, (int)(in->imm[3] & 0xFF), (int)((in->imm[3] >> 8) & 0xFF),
                                 (int)((in->imm[3] >> 16) & 1), scale, B[in->o[0]], B[in->o[1]])) err = 7;
            break;
        }
        case VOP_BIAS: {
            const vz_tensor *W = weight_of(c, in->imm[0], &err);
            if (err) break;
            const vzx_reg *ra = &rt->regs[in->o[0]];
            const int n = nrows(c, ra), M = (int)ra->cols;
            if (W->dtype != VZ_DT_F32 || W->K != 0 || W->M != M) { err = 3; break; }
            const float *bb = (const float *)W->w;
            float *y = B[in->o[0]];
            #pragma omp parallel for schedule(static) if (n >= PAR_ROWS)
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
        if (rt->tr) {                                      /* phase 11 trace (thread-safe slot reservation) */
            const int k = __atomic_fetch_add(&rt->tr_n, 1, __ATOMIC_RELAXED);
            if (k < rt->tr_cap) {
                vz_trace_rec *r = &rt->tr[k];
                memset(r, 0, sizeof *r);
                r->seq = k; r->pc = (int)pc; r->op = in->op; r->expert = c->expert;
                r->layer = in_region ? -1 : rt->inst_layer[pc];
                const int src = in->o[1] != 0xFFFF ? in->o[1] : in->o[0];
                r->rows = (in->o[0] != 0xFFFF) ? nrows(c, &rt->regs[in->o[0]]) : nrows(c, &rt->regs[src]);
                if (in->op == VOP_QMV && (in->flags & VZX_FLAG_LAST) && !(rt->regs[in->o[0]].rows == VZX_ROWS_OUT && rt->out_all)) r->rows = 1;
                r->in_cols = src != 0xFFFF ? (int)rt->regs[src].cols : 0;
                r->out_cols = in->o[0] != 0xFFFF ? (int)rt->regs[in->o[0]].cols : 0;
                for (int q = 0; q < 6; q++) r->o[q] = in->o[q];
                r->w_dtype = -1; r->ctx = rt->pos + rt->T; r->flags = in_region;
                if ((in->op == VOP_QMV || in->op == VOP_EMB || in->op == VOP_BIAS || (in->op == VOP_NORM && in->imm[0] != 0xFFFFFFFFu))) {
                    int e2 = 0;
                    const vz_tensor *W = (in->op == VOP_EMB && rt->stream && in->imm[0] < rt->h.n_weights && rt->w[in->imm[0]].rows_only) ? NULL : weight_of(c, in->imm[0], &e2);
                    if (W && !e2) {
                        r->w_dtype = W->dtype; r->w_M = W->M; r->w_K = W->K;
                        r->w_bytes = in->op == VOP_EMB ? (int64_t)r->rows * tensor_bytes(W) / (W->M ? W->M : 1) : tensor_bytes(W);
                    }
                }
                if (in->op == VOP_DSP) { r->layer = rt->w[in->imm[0]].layer; r->n_assign = rt->T * rt->topk; }
                if (in_region && (in->imm[0] & VZX_W_EXPERT)) r->layer = rt->w[(in->imm[0] >> 4) & 0x7FF].layer;
            }
        }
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

int64_t vz_rt_out_size(const vz_rt *rt, int T, int out_all) {
    const vzx_reg *r = &rt->regs[rt->h.out_reg];
    const int64_t rows = r->rows == VZX_ROWS_FIXED ? (int64_t)r->rows_fixed : r->rows == VZX_ROWS_T ? T : out_all ? T : 1;
    return rows * r->cols;
}

int vz_rt_run(vz_rt *rt, const int32_t *tokens, int T, int pos, int out_all, void *out) {
    if (T < 1 || T > rt->max_t || pos < 0 || pos + T > rt->max_seq) { snprintf(rt->err, sizeof rt->err, "bad T/pos"); return -1; }
    const double t0 = now();
    if (tokens) {      /* S8 (libFuzzer finding): T token ids fill exactly an i32 [T][1] input register */
        const vzx_reg *ir = &rt->regs[rt->h.in_reg];
        if (ir->dtype != VZX_I32 || ir->rows != VZX_ROWS_T || ir->cols != 1) {
            snprintf(rt->err, sizeof rt->err, "token ids given but the input register is not i32 [T][1]"); return -1;
        }
    }
    rt->T = T; rt->pos = pos; rt->out_all = out_all;
    if (tokens) vz_rt_set_input(rt, (int)rt->h.in_reg, tokens, T);
    rt_ctx c = {rt, rt->buf, 0, -1, NULL, {0}};
    int rc = exec(&c, 0, rt->h.n_insts);
    if (rt->stream) {
        if (!rc) {
            if (stream_goto(rt, -1) || (rt->cur_layer = -1, 0)) rc = -20;     /* release + finish the ring cycle */
            if (!rc) {
                while (rt->next_layer < rt->n_mlayers) {
                    const uint8_t *b = vz_llm_layer_acquire(rt->m, rt->next_layer);
                    if (!b) { rc = -20; break; }
                    vz_llm_layer_release(rt->m, rt->next_layer);
                    rt->st[23] += 1;
                    rt->next_layer++;
                }
            }
        }
        if (rc) {                                          /* failed step: release and resynchronise the stream */
            if (rt->cur_layer >= 0) vz_llm_layer_release(rt->m, rt->cur_layer);
            vz_llm_stream_resync(rt->m);
        }
        rt->cur_layer = -1; rt->next_layer = 0;
    }
    if (!rc && out) {
        const vzx_reg *r = &rt->regs[rt->h.out_reg];
        memcpy(out, rt->buf[rt->h.out_reg], (size_t)nrows(&c, r) * r->cols * 4);
    }
    rt->st[0] += 1; rt->st[20] += now() - t0;
    return rc;
}

int vz_rt_get(vz_rt *rt, int reg, void *out, int *rows, int *cols) {
    if (reg < 0 || reg >= (int)rt->h.n_regs || is_region_reg(&rt->regs[reg])) return -1;
    rt_ctx c = {rt, rt->buf, 0, -1, NULL, {0}};
    const int n = nrows(&c, &rt->regs[reg]);
    if (rows) *rows = n;
    if (cols) *cols = (int)rt->regs[reg].cols;
    if (out) memcpy(out, rt->buf[reg], (size_t)n * rt->regs[reg].cols * 4);
    return 0;
}

void vz_rt_stats(const vz_rt *rt, double out[32]) { memcpy(out, rt->st, sizeof rt->st); }

int vz_rt_fpga_stats(const vz_rt *rt, uint64_t out[3], int timeout_ms) {
    if (!rt) return -1;
    if (out) { out[0] = rt->fpga_rows; out[1] = rt->fpga_fallback; out[2] = rt->fpga_cpu; }
    if (timeout_ms > 0) ((vz_rt *)rt)->fpga_timeout_ms = timeout_ms;
    return 0;
}
void vz_rt_reset_stats(vz_rt *rt) {
    const double regb = rt->st[16], kvb = rt->st[17];
    memset(rt->st, 0, sizeof rt->st);
    rt->st[16] = regb; rt->st[17] = kvb;
}
