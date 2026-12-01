/* VOID ZERO — language-model runtime v1. See vz_llm.h. */
#define _GNU_SOURCE
#include "vz_llm.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <omp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

int vz_tensor_from_blob(vz_tensor *t, int dtype, const uint8_t *blob, int M, int K);

#define ALIGN 4096
enum { T_ATTN_NORM, T_WQ, T_BQ, T_WK, T_BK, T_WV, T_BV, T_WO, T_QNORM, T_KNORM, T_FFN_NORM,
       T_GATE, T_UP, T_DOWN, T_ROUTER, T_NLAYER };
static const char *LNAMES[T_NLAYER] = {"attn_norm", "wq", "bq", "wk", "bk", "wv", "bv", "wo", "q_norm", "k_norm",
                                       "ffn_norm", "w_gate", "w_up", "w_down", "router"};
enum { E_GATE, E_UP, E_DOWN, E_N };
static const char *ENAMES[E_N] = {"w_gate", "w_up", "w_down"};

/* stats layout (see vz_lib.py STAT_NAMES) */
enum { S_BYTES, S_IOWAIT, S_FWD, S_MATMUL, S_ATTN, S_NFWD, S_NTOK, S_NLAYER, S_RESIDENT, S_KV,
       S_EXP_TOUCHED, S_EXP_HIT, S_EXP_MISS, S_EXP_BYTES, S_EXP_LOAD };

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static size_t up4k(size_t n) { return (n + ALIGN - 1) / ALIGN * ALIGN; }

typedef struct { struct vz_llm *m; int id; } io_arg;

struct vz_llm {
    vzm_header h;
    vzm_entry *ents;
    int fd, fd_direct, mode, max_seq, E;
    uint8_t *all;                    /* RAM mode: whole file */
    uint8_t *glob;                   /* STREAM mode: resident global region */
    uint64_t glob_off, glob_len;
    uint64_t *lay_off, *lay_len, max_lay;          /* dense part of each layer */
    int (*lt)[T_NLAYER];                           /* tensor index per layer, -1 = absent */
    int *ex;                                       /* [L][E][E_N] tensor index of expert matrices */
    uint64_t *ex_off, *ex_len, max_ex;             /* [L][E] expert block region */
    int t_embd, t_norm, t_head;
    vz_tensor embd, norm, head;
    float *kc, *vc;
    /* dense-part streaming ring */
    int R, nio, stop;
    uint8_t **slot;
    long *ready, consumed;
    int *stripes;
    pthread_t th[32];
    io_arg ia[32];
    pthread_mutex_t mu;
    pthread_cond_t cv;
    long seq;
    /* expert cache (stream mode) */
    int n_eslots;
    uint8_t **eslot;
    int *eslot_key;                                /* l*E+e or -1 */
    long *eslot_tick, tick;
    int *key_slot;                                 /* [L*E] -> slot or -1 */
    double st[VZ_NSTATS];
    vz_dump_fn dump;
    void *dump_user;
};

uint64_t vzm_checksum(const void *buf, size_t n) {
    const uint8_t *p = buf;
    uint64_t h = 0xCBF29CE484222325ull;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, p + i, 8); h = (h ^ w) * 0x100000001B3ull; }
    if (i < n) { uint64_t w = 0; memcpy(&w, p + i, n - i); h = (h ^ w) * 0x100000001B3ull; }
    return h;
}

static void read_full(int fd, uint8_t *dst, size_t len, off_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, dst + done, len - done, off + done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { perror("vz_llm pread"); abort(); }
        done += n;
    }
}

/* ------------------------------------------------------------------ streaming I/O (dense part) */

static void *io_worker(void *p) {
    io_arg *a = p;
    struct vz_llm *m = a->m;
    for (long g = 0;; g++) {
        const int L = m->h.n_layers, s = (int)(g % m->R), l = (int)(g % L);
        pthread_mutex_lock(&m->mu);
        while (!m->stop && g - m->R >= m->consumed) pthread_cond_wait(&m->cv, &m->mu);
        int stop = m->stop;
        pthread_mutex_unlock(&m->mu);
        if (stop) return NULL;
        const size_t len = m->lay_len[l];
        const size_t per = up4k((len + m->nio - 1) / m->nio);
        const size_t from = (size_t)a->id * per < len ? (size_t)a->id * per : len;
        const size_t to = from + per < len ? from + per : len;
        for (size_t o = from; o < to; o += (4u << 20)) {
            size_t n = to - o < (4u << 20) ? to - o : (4u << 20);
            read_full(m->fd_direct, m->slot[s] + o, n, (off_t)(m->lay_off[l] + o));
        }
        pthread_mutex_lock(&m->mu);
        m->st[S_BYTES] += (double)(to - from);
        if (++m->stripes[s] == m->nio) {
            m->stripes[s] = 0; m->ready[s] = g;
            m->st[S_NLAYER] += 1;
            pthread_cond_broadcast(&m->cv);
        }
        pthread_mutex_unlock(&m->mu);
    }
}

/* base pointer such that a tensor at absolute file offset `off` lives at base + off */
static const uint8_t *acquire_layer(vz_llm *m, int l) {
    if (m->mode == VZ_MODE_RAM) return m->all;
    const long g = m->seq;
    const int s = (int)(g % m->R);
    if ((int)(g % m->h.n_layers) != l) { fprintf(stderr, "vz_llm: layer sequence desync\n"); abort(); }
    double t0 = now();
    pthread_mutex_lock(&m->mu);
    while (m->ready[s] != g) pthread_cond_wait(&m->cv, &m->mu);
    pthread_mutex_unlock(&m->mu);
    m->st[S_IOWAIT] += now() - t0;
    return m->slot[s] - m->lay_off[l];
}

static void release_layer(vz_llm *m) {
    if (m->mode == VZ_MODE_RAM) return;
    pthread_mutex_lock(&m->mu);
    m->consumed = ++m->seq;
    pthread_cond_broadcast(&m->cv);
    pthread_mutex_unlock(&m->mu);
}

/* ------------------------------------------------------------------ open / close */

static int find(const vz_llm *m, const char *name) {
    for (uint32_t i = 0; i < m->h.n_tensors; i++)
        if (!strncmp(m->ents[i].name, name, 64)) return (int)i;
    return -1;
}

static vz_tensor resolve(const vz_llm *m, int idx, const uint8_t *base) {
    const vzm_entry *e = &m->ents[idx];
    vz_tensor t;
    int M = (int)e->shape[0], K = e->ndim > 1 ? (int)e->shape[1] : 0;
    vz_tensor_from_blob(&t, (int)e->dtype, base + e->offset, M, K);
    return t;
}

static void fail(vz_llm *m, const char *msg) { fprintf(stderr, "vz_llm: %s\n", msg); vz_llm_close(m); }

vz_llm *vz_llm_open(const char *path, int mode, int max_seq, int io_threads, int ring) {
    vz_llm *m = calloc(1, sizeof *m);
    m->mode = mode; m->max_seq = max_seq; m->fd_direct = -1;
    m->fd = open(path, O_RDONLY);
    if (m->fd < 0) { perror("vz_llm open"); free(m); return NULL; }
    if (pread(m->fd, &m->h, sizeof m->h, 0) != sizeof m->h || m->h.magic != VZM1_MAGIC || m->h.version != 1) {
        fprintf(stderr, "vz_llm: not a VZM v1 file\n"); close(m->fd); free(m); return NULL;
    }
    if ((m->h.arch != 1 && m->h.arch != 2) || m->h.group != VZ_GROUP || m->h.n_experts > 256) {
        fprintf(stderr, "vz_llm: unsupported arch %u / group %u\n", m->h.arch, m->h.group);
        close(m->fd); free(m); return NULL;
    }
    const int L = (int)m->h.n_layers, E = (int)m->h.n_experts;
    m->E = E;
    m->ents = malloc(sizeof(vzm_entry) * m->h.n_tensors);
    if (pread(m->fd, m->ents, sizeof(vzm_entry) * m->h.n_tensors, ALIGN) != (ssize_t)(sizeof(vzm_entry) * m->h.n_tensors)) {
        fail(m, "short tensor table"); return NULL;
    }
    /* required tensors per architecture */
    int req[T_NLAYER] = {0};
    req[T_ATTN_NORM] = req[T_WQ] = req[T_WK] = req[T_WV] = req[T_WO] = req[T_FFN_NORM] = 1;
    if (m->h.qkv_bias) req[T_BQ] = req[T_BK] = req[T_BV] = 1;
    if (m->h.qk_norm) req[T_QNORM] = req[T_KNORM] = 1;
    if (E) req[T_ROUTER] = 1; else req[T_GATE] = req[T_UP] = req[T_DOWN] = 1;

    m->lt = malloc(sizeof(int[T_NLAYER]) * L);
    m->lay_off = calloc(L, 8); m->lay_len = calloc(L, 8);
    if (E) { m->ex = malloc(sizeof(int) * L * E * E_N); m->ex_off = calloc((size_t)L * E, 8); m->ex_len = calloc((size_t)L * E, 8); }
    char nm[96];
    for (int l = 0; l < L; l++) {
        uint64_t lo = UINT64_MAX, hi = 0;
        for (int k = 0; k < T_NLAYER; k++) {
            snprintf(nm, sizeof nm, "blk.%d.%s", l, LNAMES[k]);
            int i = find(m, nm);
            m->lt[l][k] = i;
            if (i < 0) {
                if (req[k]) { char e[128]; snprintf(e, sizeof e, "missing tensor %s", nm); fail(m, e); return NULL; }
                continue;
            }
            if (m->ents[i].offset < lo) lo = m->ents[i].offset;
            if (m->ents[i].offset + m->ents[i].nbytes > hi) hi = m->ents[i].offset + m->ents[i].nbytes;
        }
        m->lay_off[l] = lo / ALIGN * ALIGN;
        m->lay_len[l] = up4k(hi - m->lay_off[l]);
        if (m->lay_len[l] > m->max_lay) m->max_lay = m->lay_len[l];
        for (int e = 0; e < E; e++) {
            uint64_t elo = UINT64_MAX, ehi = 0;
            for (int k = 0; k < E_N; k++) {
                snprintf(nm, sizeof nm, "blk.%d.exp.%d.%s", l, e, ENAMES[k]);
                int i = find(m, nm);
                if (i < 0) { char er[128]; snprintf(er, sizeof er, "missing tensor %s", nm); fail(m, er); return NULL; }
                m->ex[((size_t)l * E + e) * E_N + k] = i;
                if (m->ents[i].offset < elo) elo = m->ents[i].offset;
                if (m->ents[i].offset + m->ents[i].nbytes > ehi) ehi = m->ents[i].offset + m->ents[i].nbytes;
            }
            const size_t ke = (size_t)l * E + e;
            m->ex_off[ke] = elo / ALIGN * ALIGN;
            m->ex_len[ke] = up4k(ehi - m->ex_off[ke]);
            if (m->ex_len[ke] > m->max_ex) m->max_ex = m->ex_len[ke];
        }
    }
    m->t_embd = find(m, "tok_embd"); m->t_norm = find(m, "out_norm");
    m->t_head = m->h.tie ? m->t_embd : find(m, "lm_head");
    if (m->t_embd < 0 || m->t_norm < 0 || m->t_head < 0) { fail(m, "missing global tensors"); return NULL; }
    m->glob_off = m->h.data_offset;
    m->glob_len = m->lay_off[0] - m->glob_off;

    off_t fsize = lseek(m->fd, 0, SEEK_END);
    if (mode == VZ_MODE_RAM) {
        m->all = aligned_alloc(ALIGN, up4k(fsize));
        if (!m->all) { fail(m, "cannot allocate RAM for the whole model (use stream mode)"); return NULL; }
        read_full(m->fd, m->all, fsize, 0);
        m->st[S_BYTES] = (double)fsize;
        m->st[S_RESIDENT] = (double)fsize;
        m->embd = resolve(m, m->t_embd, m->all);
        m->norm = resolve(m, m->t_norm, m->all);
        m->head = resolve(m, m->t_head, m->all);
    } else {
        m->glob = aligned_alloc(ALIGN, up4k(m->glob_len));
        read_full(m->fd, m->glob, m->glob_len, m->glob_off);
        m->st[S_BYTES] = (double)m->glob_len;
        const uint8_t *gb = m->glob - m->glob_off;
        m->embd = resolve(m, m->t_embd, gb);
        m->norm = resolve(m, m->t_norm, gb);
        m->head = resolve(m, m->t_head, gb);
        m->fd_direct = open(path, O_RDONLY | O_DIRECT);
        if (m->fd_direct < 0) { perror("vz_llm O_DIRECT"); fail(m, "cannot open with O_DIRECT"); return NULL; }
        m->R = ring > 1 ? ring : 2;
        m->nio = io_threads > 0 ? (io_threads < 32 ? io_threads : 32) : 2;
        m->slot = calloc(m->R, sizeof(uint8_t *));
        m->ready = malloc(sizeof(long) * m->R);
        m->stripes = calloc(m->R, sizeof(int));
        for (int i = 0; i < m->R; i++) { m->slot[i] = aligned_alloc(ALIGN, m->max_lay); m->ready[i] = -1; }
        m->st[S_RESIDENT] = (double)m->glob_len + (double)m->R * m->max_lay;
        pthread_mutex_init(&m->mu, NULL);
        pthread_cond_init(&m->cv, NULL);
        for (int i = 0; i < m->nio; i++) { m->ia[i] = (io_arg){m, i}; pthread_create(&m->th[i], NULL, io_worker, &m->ia[i]); }
        if (E) vz_llm_set_expert_cache(m, E);
    }
    const size_t kv = (size_t)L * max_seq * m->h.n_kv * m->h.head_dim;
    m->kc = calloc(kv, sizeof(float));
    m->vc = calloc(kv, sizeof(float));
    m->st[S_KV] = 2.0 * kv * sizeof(float);
    return m;
}

void vz_llm_set_expert_cache(vz_llm *m, int slots) {
    if (!m->E || m->mode != VZ_MODE_STREAM) return;
    if (slots < 1) slots = 1;
    for (int i = 0; i < m->n_eslots; i++) free(m->eslot[i]);
    free(m->eslot); free(m->eslot_key); free(m->eslot_tick); free(m->key_slot);
    m->st[S_RESIDENT] -= (double)m->n_eslots * m->max_ex;
    m->n_eslots = slots;
    m->eslot = malloc(sizeof(uint8_t *) * slots);
    m->eslot_key = malloc(sizeof(int) * slots);
    m->eslot_tick = calloc(slots, sizeof(long));
    for (int i = 0; i < slots; i++) { m->eslot[i] = aligned_alloc(ALIGN, m->max_ex); m->eslot_key[i] = -1; }
    const int nk = (int)m->h.n_layers * m->E;
    m->key_slot = malloc(sizeof(int) * nk);
    for (int i = 0; i < nk; i++) m->key_slot[i] = -1;
    m->st[S_RESIDENT] += (double)slots * m->max_ex;
}

void vz_llm_close(vz_llm *m) {
    if (!m) return;
    if (m->mode == VZ_MODE_STREAM && m->slot) {
        pthread_mutex_lock(&m->mu);
        m->stop = 1;
        pthread_cond_broadcast(&m->cv);
        pthread_mutex_unlock(&m->mu);
        for (int i = 0; i < m->nio; i++) pthread_join(m->th[i], NULL);
        for (int i = 0; i < m->R; i++) free(m->slot[i]);
        free(m->slot); free(m->ready); free(m->stripes);
    }
    for (int i = 0; i < m->n_eslots; i++) free(m->eslot[i]);
    free(m->eslot); free(m->eslot_key); free(m->eslot_tick); free(m->key_slot);
    if (m->fd_direct >= 0) close(m->fd_direct);
    if (m->fd >= 0) close(m->fd);
    free(m->all); free(m->glob); free(m->ents); free(m->lt); free(m->lay_off); free(m->lay_len);
    free(m->ex); free(m->ex_off); free(m->ex_len);
    free(m->kc); free(m->vc); free(m);
}

const vzm_header *vz_llm_header(const vz_llm *m) { return &m->h; }
void vz_llm_set_dump(vz_llm *m, vz_dump_fn fn, void *user) { m->dump = fn; m->dump_user = user; }
void vz_llm_stats(const vz_llm *m, double out[VZ_NSTATS]) { memcpy(out, m->st, sizeof m->st); }
void vz_llm_reset_stats(vz_llm *m) {
    double r = m->st[S_RESIDENT], kv = m->st[S_KV];
    memset(m->st, 0, sizeof m->st);
    m->st[S_RESIDENT] = r; m->st[S_KV] = kv;
}

/* ------------------------------------------------------------------ ops */

void vz_rmsnorm(const float *x, const float *w, int n, double eps, float *out) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float inv = (float)(1.0 / sqrt(ss / n + eps));
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

/* rotate-half RoPE (Hugging Face Llama/Qwen2/OLMoE convention) on n_heads vectors of head_dim */
void vz_rope(float *v, int n_heads, int head_dim, int pos, double theta) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; i++) {
        const float inv_freq = (float)(1.0 / pow(theta, (double)(2 * i) / head_dim));
        const float ang = (float)pos * inv_freq;   /* HF computes pos*inv_freq in float32 */
        const float c = cosf(ang), s = sinf(ang);
        for (int h = 0; h < n_heads; h++) {
            float *x = v + (size_t)h * head_dim;
            const float a = x[i], b = x[i + half];
            x[i] = a * c - b * s;
            x[i + half] = b * c + a * s;
        }
    }
}

static void add_bias(float *y, const vz_tensor *b, int T, int M) {
    const float *bb = (const float *)b->w;
    for (int t = 0; t < T; t++)
        for (int i = 0; i < M; i++) y[(size_t)t * M + i] += bb[i];
}

static void mm(vz_llm *m, const vz_tensor *W, const float *X, int T, float *Y) {
    double t0 = now();
    vz_matmul(W, X, T, Y);
    m->st[S_MATMUL] += now() - t0;
}

static void dump(vz_llm *m, const char *name, int layer, const float *d, int64_t n) {
    if (m->dump) m->dump(name, layer, d, n, m->dump_user);
}

/* ------------------------------------------------------------------ MoE */

/* make experts ids[0..n) of layer l resident; base[i] + file offset = tensor bytes */
static void experts_acquire(vz_llm *m, int l, const int *ids, int n, const uint8_t **base) {
    const int E = m->E;
    if (m->mode == VZ_MODE_RAM) { for (int i = 0; i < n; i++) base[i] = m->all; return; }
    int miss[256], slot_of[256], nmiss = 0;
    for (int i = 0; i < n; i++) {
        const int key = l * E + ids[i];
        int s = m->key_slot[key];
        if (s >= 0) { m->st[S_EXP_HIT] += 1; m->eslot_tick[s] = ++m->tick; slot_of[i] = s; continue; }
        /* victim: least recently used slot, within this layer's partition of the cache, not holding
         * an expert of the current chunk. A single global LRU thrashes: a decode step touches
         * L*top_k experts in a fixed layer order, which evicts everything before it is reused. */
        int best = -1;
        const int per = m->n_eslots / (int)m->h.n_layers;
        const int c_lo = per >= 1 ? l * per : 0, c_hi = per >= 1 ? c_lo + per : m->n_eslots;
        for (int c = c_lo; c < c_hi; c++) {
            int k2 = m->eslot_key[c], inchunk = 0;
            for (int j = 0; j < n && k2 >= 0; j++) if (k2 == l * E + ids[j]) { inchunk = 1; break; }
            if (inchunk) continue;
            if (best < 0 || m->eslot_tick[c] < m->eslot_tick[best]) best = c;
        }
        if (best < 0) { fprintf(stderr, "vz_llm: expert cache too small for chunk\n"); abort(); }
        if (m->eslot_key[best] >= 0) m->key_slot[m->eslot_key[best]] = -1;
        m->eslot_key[best] = key; m->key_slot[key] = best; m->eslot_tick[best] = ++m->tick;
        slot_of[i] = best;
        miss[nmiss++] = i;
        m->st[S_EXP_MISS] += 1;
    }
    double t0 = now();
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nmiss < 8 ? (nmiss > 0 ? nmiss : 1) : 8)
    for (int j = 0; j < nmiss; j++) {
        const int i = miss[j];
        const size_t ke = (size_t)l * E + ids[i];
        read_full(m->fd_direct, m->eslot[slot_of[i]], m->ex_len[ke], (off_t)m->ex_off[ke]);
    }
    for (int j = 0; j < nmiss; j++) {
        const double b = (double)m->ex_len[(size_t)l * E + ids[miss[j]]];
        m->st[S_EXP_BYTES] += b;
        m->st[S_BYTES] += b;
    }
    const double dt = now() - t0;
    m->st[S_EXP_LOAD] += dt;
    m->st[S_IOWAIT] += dt;
    for (int i = 0; i < n; i++) base[i] = m->eslot[slot_of[i]] - m->ex_off[(size_t)l * E + ids[i]];
}

static void moe_block(vz_llm *m, int l, const uint8_t *lbase, const float *xn, int T, float *out) {
    const vzm_header *h = &m->h;
    const int d = h->d_model, E = m->E, K = h->top_k, ff = h->exp_ff;
    vz_tensor Wr = resolve(m, m->lt[l][T_ROUTER], lbase);
    float *rl = malloc(sizeof(float) * T * E);
    mm(m, &Wr, xn, T, rl);
    dump(m, "router", l, rl, (int64_t)T * E);
    int *sel = malloc(sizeof(int) * T * K);
    float *wsel = malloc(sizeof(float) * T * K);
    for (int t = 0; t < T; t++) {                     /* softmax over experts, then top-k */
        float *r = rl + (size_t)t * E, mx = r[0], p[256];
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
        if (h->norm_topk) for (int k = 0; k < K; k++) wsel[t * K + k] = (float)(wsel[t * K + k] / tot);
    }
    int cnt[256] = {0}, needed[256], nneed = 0;
    for (int i = 0; i < T * K; i++) cnt[sel[i]]++;
    for (int e = 0; e < E; e++) if (cnt[e]) needed[nneed++] = e;
    memset(out, 0, sizeof(float) * T * d);
    float *X = malloc(sizeof(float) * T * d), *g = malloc(sizeof(float) * (size_t)T * ff),
          *u = malloc(sizeof(float) * (size_t)T * ff), *y = malloc(sizeof(float) * T * d);
    int *tok = malloc(sizeof(int) * T);
    float *tw = malloc(sizeof(float) * T);
    const int per = m->mode == VZ_MODE_STREAM ? m->n_eslots / (int)h->n_layers : 0;
    const int chunk = m->mode == VZ_MODE_STREAM ? (per >= 1 ? per : m->n_eslots) : nneed;
    for (int c0 = 0; c0 < nneed; c0 += chunk) {
        const int nc = nneed - c0 < chunk ? nneed - c0 : chunk;
        const uint8_t *base[256];
        experts_acquire(m, l, needed + c0, nc, base);
        for (int ci = 0; ci < nc; ci++) {
            const int e = needed[c0 + ci];
            const int *ix = m->ex + ((size_t)l * E + e) * E_N;
            m->st[S_EXP_TOUCHED] += (double)m->ex_len[(size_t)l * E + e];
            vz_tensor Wg = resolve(m, ix[E_GATE], base[ci]), Wu = resolve(m, ix[E_UP], base[ci]),
                      Wd = resolve(m, ix[E_DOWN], base[ci]);
            int n = 0;
            for (int t = 0; t < T; t++)
                for (int k = 0; k < K; k++)
                    if (sel[t * K + k] == e) {
                        tok[n] = t; tw[n] = wsel[t * K + k];
                        memcpy(X + (size_t)n * d, xn + (size_t)t * d, sizeof(float) * d);
                        n++;
                    }
            mm(m, &Wg, X, n, g);
            mm(m, &Wu, X, n, u);
            for (size_t i = 0; i < (size_t)n * ff; i++) { float a = g[i]; g[i] = a / (1.f + expf(-a)) * u[i]; }
            mm(m, &Wd, g, n, y);
            for (int j = 0; j < n; j++)
                for (int i = 0; i < d; i++) out[(size_t)tok[j] * d + i] += tw[j] * y[(size_t)j * d + i];
        }
    }
    free(rl); free(sel); free(wsel); free(X); free(g); free(u); free(y); free(tok); free(tw);
}

/* ------------------------------------------------------------------ forward */

int vz_llm_forward(vz_llm *m, const int32_t *tok, int T, int pos, float *logits, int all_logits) {
    const vzm_header *h = &m->h;
    const int d = h->d_model, nh = h->n_heads, nkv = h->n_kv, hd = h->head_dim, V = h->vocab;
    const int L = h->n_layers, qd = nh * hd, kvd = nkv * hd, grp = nh / nkv;
    const int ff = m->E ? (int)h->exp_ff : (int)h->d_ff;
    if (pos + T > m->max_seq || T <= 0) return -1;
    for (int t = 0; t < T; t++) if (tok[t] < 0 || tok[t] >= V) { fprintf(stderr, "vz_llm: token %d out of range\n", tok[t]); return -2; }
    double t_start = now();
    float *x = malloc(sizeof(float) * T * d), *xn = malloc(sizeof(float) * T * d);
    float *q = malloc(sizeof(float) * T * qd), *k = malloc(sizeof(float) * T * kvd), *v = malloc(sizeof(float) * T * kvd);
    float *att = malloc(sizeof(float) * T * qd), *o = malloc(sizeof(float) * T * d);
    float *g = malloc(sizeof(float) * (size_t)T * ff), *u = malloc(sizeof(float) * (size_t)T * ff);

    for (int t = 0; t < T; t++) vz_dequant_row(&m->embd, tok[t], x + (size_t)t * d);
    dump(m, "embed", -1, x, (int64_t)T * d);

    for (int l = 0; l < L; l++) {
        const uint8_t *base = acquire_layer(m, l);
        vz_tensor W[T_NLAYER];
        for (int i = 0; i < T_NLAYER; i++) if (m->lt[l][i] >= 0) W[i] = resolve(m, m->lt[l][i], base);
        float *kc = m->kc + (size_t)l * m->max_seq * kvd, *vc = m->vc + (size_t)l * m->max_seq * kvd;

        /* --- attention block --- */
        for (int t = 0; t < T; t++) vz_rmsnorm(x + (size_t)t * d, (const float *)W[T_ATTN_NORM].w, d, h->rms_eps, xn + (size_t)t * d);
        dump(m, "attn_norm", l, xn, (int64_t)T * d);
        mm(m, &W[T_WQ], xn, T, q);
        mm(m, &W[T_WK], xn, T, k);
        mm(m, &W[T_WV], xn, T, v);
        if (m->lt[l][T_BQ] >= 0) { add_bias(q, &W[T_BQ], T, qd); add_bias(k, &W[T_BK], T, kvd); add_bias(v, &W[T_BV], T, kvd); }
        if (m->lt[l][T_QNORM] >= 0)
            for (int t = 0; t < T; t++) {
                vz_rmsnorm(q + (size_t)t * qd, (const float *)W[T_QNORM].w, qd, h->rms_eps, q + (size_t)t * qd);
                vz_rmsnorm(k + (size_t)t * kvd, (const float *)W[T_KNORM].w, kvd, h->rms_eps, k + (size_t)t * kvd);
            }
        for (int t = 0; t < T; t++) {
            vz_rope(q + (size_t)t * qd, nh, hd, pos + t, h->rope_theta);
            vz_rope(k + (size_t)t * kvd, nkv, hd, pos + t, h->rope_theta);
            memcpy(kc + (size_t)(pos + t) * kvd, k + (size_t)t * kvd, sizeof(float) * kvd);
            memcpy(vc + (size_t)(pos + t) * kvd, v + (size_t)t * kvd, sizeof(float) * kvd);
        }
        double ta = now();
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
                        const float *kk = kc + (size_t)j * kvd + (size_t)kh * hd;
                        float s = 0.f;
                        for (int i = 0; i < hd; i++) s += qq[i] * kk[i];
                        sc[j] = s * scale;
                        if (sc[j] > mx) mx = sc[j];
                    }
                    double sum = 0;
                    for (int j = 0; j <= p; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
                    const float inv = (float)(1.0 / sum);
                    float *out = att + (size_t)t * qd + (size_t)hh * hd;
                    for (int i = 0; i < hd; i++) out[i] = 0.f;
                    for (int j = 0; j <= p; j++) {
                        const float *vv = vc + (size_t)j * kvd + (size_t)kh * hd;
                        const float pj = sc[j] * inv;
                        for (int i = 0; i < hd; i++) out[i] += pj * vv[i];
                    }
                }
            free(sc);
        }
        m->st[S_ATTN] += now() - ta;
        mm(m, &W[T_WO], att, T, o);
        dump(m, "attn_out", l, o, (int64_t)T * d);
        for (size_t i = 0; i < (size_t)T * d; i++) x[i] += o[i];

        /* --- MLP block: dense SwiGLU or sparse MoE --- */
        for (int t = 0; t < T; t++) vz_rmsnorm(x + (size_t)t * d, (const float *)W[T_FFN_NORM].w, d, h->rms_eps, xn + (size_t)t * d);
        if (m->E) {
            moe_block(m, l, base, xn, T, o);
        } else {
            mm(m, &W[T_GATE], xn, T, g);
            mm(m, &W[T_UP], xn, T, u);
            for (size_t i = 0; i < (size_t)T * ff; i++) { float a = g[i]; g[i] = a / (1.f + expf(-a)) * u[i]; }
            mm(m, &W[T_DOWN], g, T, o);
        }
        dump(m, "mlp_out", l, o, (int64_t)T * d);
        for (size_t i = 0; i < (size_t)T * d; i++) x[i] += o[i];
        dump(m, "layer_out", l, x, (int64_t)T * d);
        release_layer(m);
    }

    /* --- final norm + LM head --- */
    const int t_first = all_logits ? 0 : T - 1, nt = T - t_first;
    for (int t = t_first; t < T; t++) vz_rmsnorm(x + (size_t)t * d, (const float *)m->norm.w, d, h->rms_eps, xn + (size_t)t * d);
    dump(m, "final_norm", -1, xn + (size_t)t_first * d, (int64_t)nt * d);
    mm(m, &m->head, xn + (size_t)t_first * d, nt, logits);

    free(x); free(xn); free(q); free(k); free(v); free(att); free(o); free(g); free(u);
    m->st[S_FWD] += now() - t_start;
    m->st[S_NFWD] += 1;
    m->st[S_NTOK] += T;
    return 0;
}

/* ------------------------------------------------------------------ sampling */

static int cmp_desc(const void *a, const void *b) {
    float x = ((const float *)a)[0], y = ((const float *)b)[0];
    return (x < y) - (x > y);
}

int vz_sample(const float *logits, int n, float temperature, float top_p, uint64_t *rng) {
    int best = 0;
    for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
    if (temperature <= 0.f) return best;
    float (*pi)[2] = malloc(sizeof(float[2]) * n);
    double sum = 0;
    for (int i = 0; i < n; i++) { pi[i][0] = expf((logits[i] - logits[best]) / temperature); pi[i][1] = (float)i; sum += pi[i][0]; }
    qsort(pi, n, sizeof(float[2]), cmp_desc);
    double cut = 0; int keep = 0;
    while (keep < n) { cut += pi[keep][0] / sum; keep++; if (cut >= top_p) break; }
    /* SplitMix64 step: well mixed even for small/sequential seeds */
    uint64_t z = (*rng += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    double r = (z >> 11) * (1.0 / 9007199254740992.0) * cut, acc = 0;
    int pick = (int)pi[keep - 1][1];
    for (int i = 0; i < keep; i++) { acc += pi[i][0] / sum; if (acc >= r) { pick = (int)pi[i][1]; break; } }
    free(pi);
    return pick;
}

/* ------------------------------------------------------------------ integrity */

int vz_llm_verify(vz_llm *m) {
    int bad = 0;
    for (uint32_t i = 0; i < m->h.n_tensors; i++) {
        const vzm_entry *e = &m->ents[i];
        uint8_t *buf = malloc(e->nbytes);
        if (pread(m->fd, buf, e->nbytes, e->offset) != (ssize_t)e->nbytes) { bad++; free(buf); continue; }
        if (vzm_checksum(buf, e->nbytes) != e->fnv64) { fprintf(stderr, "vz_llm: checksum mismatch %s\n", e->name); bad++; }
        if (m->mode == VZ_MODE_RAM && memcmp(buf, m->all + e->offset, e->nbytes)) bad++;
        free(buf);
    }
    return bad;
}
