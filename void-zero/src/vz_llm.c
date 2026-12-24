/* VOID ZERO — language-model runtime v1. See vz_llm.h. */
#define _GNU_SOURCE
#include "vz_llm.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>

int vz_tensor_from_blob(vz_tensor *t, int dtype, const uint8_t *blob, int M, int K);
void vz_act_group_norms(int dtype, const float *x, int K, float *out);

#define ALIGN 4096
enum { T_ATTN_NORM, T_WQ, T_BQ, T_WK, T_BK, T_WV, T_BV, T_WO, T_QNORM, T_KNORM, T_FFN_NORM,
       T_GATE, T_UP, T_DOWN, T_ROUTER, T_NLAYER };
static const char *LNAMES[T_NLAYER] = {"attn_norm", "wq", "bq", "wk", "bk", "wv", "bv", "wo", "q_norm", "k_norm",
                                       "ffn_norm", "w_gate", "w_up", "w_down", "router"};
enum { E_GATE, E_UP, E_DOWN, E_N };
static const char *ENAMES[E_N] = {"w_gate", "w_up", "w_down"};

/* stats layout (see vz_lib.py STAT_NAMES) */
enum { S_BYTES, S_IOWAIT, S_FWD, S_MATMUL, S_ATTN, S_NFWD, S_NTOK, S_NLAYER, S_RESIDENT, S_KV,
       S_EXP_TOUCHED, S_EXP_HIT, S_EXP_MISS, S_EXP_BYTES, S_EXP_LOAD,
       S_DENSE_HIT, S_DENSE_MISS, S_DENSE_BYTES, S_EMB_BYTES,
       S_MEM_GLOBAL, S_MEM_RING, S_MEM_DENSE, S_MEM_EXPERT,
       S_PF_ISSUED, S_PF_BYTES, S_PF_HIT, S_PF_WASTE, S_PF_WAIT, S_PF_PRED_HIT, S_PF_PRED_TRUE, S_PF_PRED_N,
       S_REFUSALS, S_RECOVERIES, S_IO_RETRIES };

/* Large buffers (layers, experts, ring, globals) are mmap-ed directly so that freeing them returns the memory
 * to the OS at once. With malloc, glibc's dynamic mmap threshold moves multi-MB blocks to the heap after the
 * first free, and a shrinking expert cache did NOT lower the process's memory (measured in phase 8: the cgroup
 * refused a lower limit because usage stayed at its peak). A 4 KiB header keeps the mapping size. */
static void *big_alloc(size_t n) {
    const size_t tot = ((n + 4095) & ~(size_t)4095) + 4096;
    void *p = mmap(NULL, tot, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return NULL;
    *(size_t *)p = tot;
    return (uint8_t *)p + 4096;
}

static void big_free(void *q) {
    if (!q) return;
    uint8_t *p = (uint8_t *)q - 4096;
    munmap(p, *(size_t *)p);
}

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
    /* KV cache (phase 8): paged, allocated on demand; f32 or int8 with one scale per (position, kv head) */
    int kv_type, kv_page, kv_npages;               /* VZ_KV_F32 / VZ_KV_Q8, positions per page, pages per layer */
    uint8_t **kpg, **vpg;                          /* [L][kv_npages] page pointers (NULL until written) */
    double kv_alloc;                               /* bytes of allocated KV pages (active session) */
    /* KV sessions (final audit): independent sequences on one loaded model. The active session's pages are in
     * kpg/vpg/kv_alloc/kv_used; inactive ones are parked in sess[] (switching swaps pointers, no copy). */
    struct { uint8_t **kpg, **vpg; double alloc; int used, live; } sess[VZ_MAX_SESSIONS];
    int cur_sess;
    double kv_alloc_other;                         /* bytes of KV pages of the inactive sessions */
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
    int n_eslots, io_started;
    int *pl_lo, *pl_hi;                            /* expert-cache partition [lo,hi) of each layer */
    /* dense-layer residency (stream mode) */
    uint8_t **dres;                                /* resident copy of a layer's dense region, or NULL */
    int *dres_want;                                /* planner: keep layer resident */
    int *sorder, n_sorder;                         /* layers that are streamed, in execution order */
    double *ld_reads, *ld_bytes, *le_reads, *le_bytes;   /* per-layer disk reads (dense / experts) */
    /* runtime monitor (phase 8): per-layer cache behaviour and read latency */
    double *le_hits, *le_miss, *le_load_s, *ld_load_s;
    double rd_lat_sum, rd_lat_max, rd_n;            /* synchronous expert reads: seconds per read */
    int kv_used;                                    /* highest KV position written + 1 */
    /* online expert-selection trace: ring of [tr_cap][L][K] */
    int16_t *tr; int tr_cap, tr_n, tr_head, tr_base;
    /* phase 8 memory safety: engine-managed memory limit, refusal reasons, recovery */
    uint64_t mem_limit;
    int kv_reserve;                                 /* KV positions the budget reserves (<= max_seq) */
    uint8_t *bounce;                                /* temporary layer buffer for the recovery path */
    volatile int io_err;
    char last_err[256];
    /* globals loaded tensor by tensor (stream mode) */
    uint8_t *gbuf_norm, *gbuf_head, *gbuf_embd;
    int embd_res;
    uint8_t *rowbuf;                               /* aligned scratch for on-demand embedding rows */
    /* expert prefetch (decode only): predictions are hints; correctness never depends on them */
    int pf_look, pf_topn, pf_mode, pf_nth, pf_stop;
    float *pf_table;                               /* mode 2: [L][E][E] score of expert e at l+look given j at l */
    /* LM head modes (phase 8 part E) */
    int head_mode, head_topk, n_hot;
    int *hot_ids; uint8_t *hot_buf; vz_tensor hot;   /* resident copy of the hot rows */
    float *row_gnorm;                                /* [V][G] group norms of every dequantised head row */
    uint8_t *hblk;                                   /* block read buffer */
    double head_rows_computed, head_bytes_read, head_calls;
    int *eslot_loading, *eslot_pref;               /* slot being filled by a prefetch / prefetched-and-unused */
    int *pf_job_slot, pf_jh, pf_jt, pf_jcap;       /* job ring buffer */
    pthread_t pf_th[8];
    pthread_mutex_t pfmu;
    pthread_mutex_t stmu;   /* S8: byte / read counters shared with the I/O and prefetch workers; always taken last */
    pthread_cond_t pfcv, pfdone;
    int *pf_pred, *pf_npred;                       /* last prediction per layer [L][topn] */
    int *last_sel;                                 /* [L][K] selection of the last decoded token */
    uint8_t **eslot;
    int *eslot_key;                                /* l*E+e or -1 */
    long *eslot_tick, tick;
    int *key_slot;                                 /* [L*E] -> slot or -1 */
    double st[VZ_NSTATS];
    vz_dump_fn dump;
    void *dump_user;
    int expert_par;                                /* 1: experts in parallel for small T (default) */
    vz_expert_offload_fn offload;                  /* near-data expert execution (phase 8.1), NULL = local */
    void *offload_user;
    double off_st[4];                              /* calls, fallbacks, bytes to device, bytes from device */
};

uint64_t vzm_checksum(const void *buf, size_t n) {
    const uint8_t *p = buf;
    uint64_t h = 0xCBF29CE484222325ull;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, p + i, 8); h = (h ^ w) * 0x100000001B3ull; }
    if (i < n) { uint64_t w = 0; memcpy(&w, p + i, n - i); h = (h ^ w) * 0x100000001B3ull; }
    return h;
}

/* test hooks (process-wide): make the next N reads fail / the next N dense loads arrive corrupted */
static int g_fault_read_fail, g_fault_corrupt;
static long g_io_retries;

void vz_llm_inject_fault(int kind, int count) {
    if (kind == 1) __atomic_store_n(&g_fault_read_fail, count, __ATOMIC_SEQ_CST);
    if (kind == 2) __atomic_store_n(&g_fault_corrupt, count, __ATOMIC_SEQ_CST);
}

static int take_fault(int *ctr) {
    int v = __atomic_load_n(ctr, __ATOMIC_SEQ_CST);
    while (v > 0) if (__atomic_compare_exchange_n(ctr, &v, v - 1, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) return 1;
    return 0;
}

/* returns 0, or -1 after 3 failed attempts (transient errors are retried with a short back-off) */
static int read_full(int fd, uint8_t *dst, size_t len, off_t off) {
    for (int attempt = 0; attempt < 3; attempt++) {
        if (attempt) { usleep(1000 * attempt); __atomic_fetch_add(&g_io_retries, 1L, __ATOMIC_RELAXED); }
        if (take_fault(&g_fault_read_fail)) continue;              /* injected failure */
        size_t done = 0;
        int bad = 0;
        while (done < len) {
            ssize_t n = pread(fd, dst + done, len - done, off + done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { bad = 1; break; }
            done += n;
        }
        if (!bad) return 0;
    }
    fprintf(stderr, "vz_llm: read of %zu bytes at offset %lld failed after 3 attempts\n", len, (long long)off);
    return -1;
}

/* ------------------------------------------------------------------ streaming I/O (dense part) */

#define ST_LOCK(m)   pthread_mutex_lock((pthread_mutex_t *)&(m)->stmu)
#define ST_UNLOCK(m) pthread_mutex_unlock((pthread_mutex_t *)&(m)->stmu)

static void *io_worker(void *p) {
    io_arg *a = p;
    struct vz_llm *m = a->m;
    for (long g = 0;; g++) {
        const int s = (int)(g % m->R);
        pthread_mutex_lock(&m->mu);
        const int l = m->n_sorder ? m->sorder[g % m->n_sorder] : 0;
        pthread_mutex_unlock(&m->mu);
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
            if (read_full(m->fd_direct, m->slot[s] + o, n, (off_t)(m->lay_off[l] + o))) m->io_err = 1;
        }
        pthread_mutex_lock(&m->mu);
        ST_LOCK(m);
        m->st[S_BYTES] += (double)(to - from);
        m->ld_bytes[l] += (double)(to - from);
        m->st[S_DENSE_BYTES] += (double)(to - from);
        ST_UNLOCK(m);
        if (++m->stripes[s] == m->nio) {
            m->stripes[s] = 0; m->ready[s] = g;
            ST_LOCK(m);
            m->st[S_NLAYER] += 1;
            m->ld_reads[l] += 1;
            m->st[S_DENSE_MISS] += 1;
            ST_UNLOCK(m);
            pthread_cond_broadcast(&m->cv);
        }
        pthread_mutex_unlock(&m->mu);
    }
}

static int layer_verify(const vz_llm *m, int l, const uint8_t *base);
static void pf_drain(vz_llm *m);
static void io_start(vz_llm *m);
static void pf_stop_threads(vz_llm *m);

static uint64_t engine_mem(const vz_llm *m);
static int mem_check(vz_llm *m, double add, const char *what);

/* read layer l's dense region into buf and verify every tensor checksum; one re-read on mismatch.
 * returns 0, -2 (I/O error) or -3 (checksum still wrong) */
static int layer_read_verified(vz_llm *m, int l, uint8_t *buf) {
    const size_t len = m->lay_len[l], step = 4u << 20;
    const int nchunk = (int)((len + step - 1) / step);
    for (int attempt = 0; attempt < 2; attempt++) {
        int err = 0;
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nchunk < 4 ? nchunk : 4) reduction(|:err)
        for (int c = 0; c < nchunk; c++) {
            const size_t o = (size_t)c * step, n = len - o < step ? len - o : step;
            err |= read_full(m->fd_direct, buf + o, n, (off_t)(m->lay_off[l] + o)) != 0;
        }
        if (err) { snprintf(m->last_err, sizeof m->last_err, "I/O error while reading layer %d", l); return -2; }
        if (take_fault(&g_fault_corrupt)) buf[len / 2] ^= 0x5A;    /* injected corruption */
        if (!layer_verify(m, l, buf - m->lay_off[l])) {
            if (attempt) m->st[S_RECOVERIES] += 1;                /* recovered by re-reading */
            return 0;
        }
        fprintf(stderr, "vz_llm: checksum mismatch in layer %d (attempt %d)\n", l, attempt + 1);
    }
    snprintf(m->last_err, sizeof m->last_err, "layer %d: checksum mismatch after re-read (file damaged?)", l);
    return -3;
}

/* load layer l's dense region into its resident buffer (once). returns 0, -1 (memory refused / unavailable),
 * -2 / -3 (I/O or integrity error). */
static int dense_load(vz_llm *m, int l) {
    double t0 = now();
    /* a resident load must leave room for the recovery buffer, so a later refusal can always fall back */
    if (mem_check(m, (double)m->lay_len[l] + (m->bounce ? 0.0 : (double)m->max_lay), "resident dense layer (+ recovery reserve)")) return -1;
    m->dres[l] = big_alloc(m->lay_len[l]);
    if (!m->dres[l]) {
        snprintf(m->last_err, sizeof m->last_err, "malloc failed for resident layer %d", l);
        m->st[S_REFUSALS] += 1;
        return -1;
    }
    const size_t len = m->lay_len[l];
    const int rc = layer_read_verified(m, l, m->dres[l]);
    if (rc) { big_free(m->dres[l]); m->dres[l] = NULL; return rc; }
    ST_LOCK(m);
    m->ld_reads[l] += 1; m->ld_bytes[l] += (double)len; m->ld_load_s[l] += now() - t0;
    m->st[S_BYTES] += (double)len; m->st[S_DENSE_BYTES] += (double)len; m->st[S_DENSE_MISS] += 1;
    ST_UNLOCK(m);
    m->st[S_MEM_DENSE] += (double)len;
    m->st[S_IOWAIT] += now() - t0;
    return 0;
}

/* base pointer such that a tensor at absolute file offset `off` lives at base + off */
static const uint8_t *acquire_layer(vz_llm *m, int l) {
    if (m->mode == VZ_MODE_RAM) return m->all;
    if (m->dres_want[l]) {                       /* resident: load on first use, then never re-read */
        if (m->dres[l]) { m->st[S_DENSE_HIT] += 1; return m->dres[l] - m->lay_off[l]; }
        const int rc = dense_load(m, l);
        if (!rc) return m->dres[l] - m->lay_off[l];
        if (rc != -1) return NULL;                                /* I/O / integrity error: report */
        /* recovery path: no memory for a resident copy -> read the layer into a temporary bounce buffer
         * (one layer, reused), i.e. stream it synchronously for this step */
        if (!m->bounce) {
            if (mem_check(m, (double)m->max_lay, "recovery bounce buffer")) return NULL;
            m->bounce = big_alloc(m->max_lay);
            if (!m->bounce) return NULL;
        }
        double t0 = now();
        if (layer_read_verified(m, l, m->bounce)) return NULL;
        m->st[S_IOWAIT] += now() - t0;
        ST_LOCK(m);
        m->st[S_BYTES] += (double)m->lay_len[l]; m->st[S_DENSE_BYTES] += (double)m->lay_len[l];
        m->ld_reads[l] += 1; m->ld_bytes[l] += (double)m->lay_len[l];
        ST_UNLOCK(m);
        m->st[S_RECOVERIES] += 1;
        return m->bounce - m->lay_off[l];
    }
    if (!m->io_started) io_start(m);
    const long g = m->seq;
    const int s = (int)(g % m->R);
    if (m->sorder[g % m->n_sorder] != l) { fprintf(stderr, "vz_llm: layer sequence desync\n"); abort(); }
    double t0 = now();
    pthread_mutex_lock(&m->mu);
    while (m->ready[s] != g) pthread_cond_wait(&m->cv, &m->mu);
    pthread_mutex_unlock(&m->mu);
    m->st[S_IOWAIT] += now() - t0;
    if (m->io_err) { snprintf(m->last_err, sizeof m->last_err, "I/O error while streaming layer %d", l); return NULL; }
    return m->slot[s] - m->lay_off[l];
}

static void release_layer(vz_llm *m, int l) {
    if (m->mode == VZ_MODE_RAM || m->dres_want[l]) return;
    pthread_mutex_lock(&m->mu);
    m->consumed = ++m->seq;
    pthread_cond_broadcast(&m->cv);
    pthread_mutex_unlock(&m->mu);
}

static void io_start(vz_llm *m) {
    m->stop = 0; m->seq = 0; m->consumed = 0;
    for (int i = 0; i < m->R; i++) { m->ready[i] = -1; m->stripes[i] = 0; }
    m->io_started = 1;
    if (!m->n_sorder) return;
    for (int i = 0; i < m->nio; i++) { m->ia[i] = (io_arg){m, i}; pthread_create(&m->th[i], NULL, io_worker, &m->ia[i]); }
}

static void io_stop(vz_llm *m) {
    if (!m->slot || !m->io_started) return;
    m->io_started = 0;
    pthread_mutex_lock(&m->mu);
    const int running = !m->stop && m->n_sorder;
    m->stop = 1;
    pthread_cond_broadcast(&m->cv);
    pthread_mutex_unlock(&m->mu);
    if (running) for (int i = 0; i < m->nio; i++) pthread_join(m->th[i], NULL);
}

/* read [off, off+len) with O_DIRECT into a new aligned buffer; returns pointer to byte `off` */
static uint8_t *load_region(vz_llm *m, uint64_t off, uint64_t len, uint8_t **owner) {
    const uint64_t a = off / ALIGN * ALIGN, e = up4k(off + len);
    uint8_t *buf = big_alloc(e - a);
    const int oom = !buf;
    if (oom || read_full(m->fd_direct, buf, e - a, (off_t)a)) {   /* never hand out a partly read buffer */
        if (buf) big_free(buf);
        snprintf(m->last_err, sizeof m->last_err, "%s %llu bytes at offset %llu",
                 oom ? "cannot allocate" : "read error loading", (unsigned long long)(e - a), (unsigned long long)a);
        *owner = NULL;
        return NULL;
    }
    *owner = buf;
    ST_LOCK(m);
    m->st[S_BYTES] += (double)(e - a);
    ST_UNLOCK(m);
    m->st[S_MEM_GLOBAL] += (double)(e - a);
    return buf + (off - a);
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


/* Phase 17: a VZM file is untrusted input. The header's geometry and every tensor table entry are checked before any
 * pointer is formed: names terminated, dtypes known, sizes consistent with the shape, data inside the file, and each
 * tensor the engine uses shaped exactly as the architecture requires. */
static uint64_t pad64u(uint64_t n) { return (n + 63) / 64 * 64; }
static uint64_t ent_need(const vzm_entry *e) {
    const uint64_t M = e->shape[0], K = e->ndim > 1 ? e->shape[1] : 0;
    if (e->dtype == VZ_DT_F32) return 4 * M * (K ? K : 1);
    if (e->dtype == VZ_DT_MXFP4) return pad64u(M * K / 2) + M * (K / VZ_MX_BLOCK);
    const uint64_t nw = e->dtype == VZ_DT_Q4 ? M * K / 2 : M * K, G = K / VZ_GROUP;
    return pad64u(nw) + pad64u(M * G * 2) + M * G * 2;   /* last array need not be padded */
}

static const char *validate_header(const vzm_header *h, uint64_t fsize) {
    if (h->n_tensors == 0 || h->n_tensors > (1u << 20)) return "tensor count";
    if (h->n_layers == 0 || h->n_layers > 4096) return "layer count";
    if (h->d_model == 0 || h->d_model > 65536 || h->d_model % VZ_GROUP) return "d_model";
    if (h->n_heads == 0 || h->n_heads > 1024 || h->n_kv == 0 || h->n_heads % h->n_kv) return "head counts";
    if (h->head_dim == 0 || h->head_dim > 1024 || h->head_dim % 2) return "head_dim";
    if ((uint64_t)h->n_heads * h->head_dim > 262144) return "attention width";
    if (h->vocab == 0 || h->vocab > (1u << 22)) return "vocabulary size";
    if (h->n_experts) {
        if (h->top_k == 0 || h->top_k > h->n_experts || h->exp_ff == 0 || h->exp_ff > (1u << 20) || h->exp_ff % VZ_GROUP) return "MoE geometry";
    } else if (h->d_ff == 0 || h->d_ff > (1u << 20) || h->d_ff % VZ_GROUP) return "d_ff";
    if (h->norm_type > 1 || !(h->rms_eps > 0 && h->rms_eps < 1) || !(h->rope_theta > 0 && h->rope_theta < 1e12)) return "norm / rope parameters";
    if (h->clip_qkv < 0 || h->clip_qkv != h->clip_qkv) return "clip_qkv";
    if (h->bos >= h->vocab && h->bos != 0xFFFFFFFFu) return "bos";
    if ((uint64_t)ALIGN + (uint64_t)h->n_tensors * sizeof(vzm_entry) > h->data_offset || h->data_offset > fsize) return "data offset";
    return NULL;
}

static const char *validate_entries(const vz_llm *m, uint64_t fsize) {
    for (uint32_t i = 0; i < m->h.n_tensors; i++) {
        const vzm_entry *e = &m->ents[i];
        if (!memchr(e->name, 0, sizeof e->name)) return "tensor name not terminated";
        if (e->dtype > VZ_DT_MXFP4 || e->ndim < 1 || e->ndim > 2) return "tensor dtype / rank";
        if (e->shape[0] == 0 || e->shape[0] > (1u << 24) || (e->ndim > 1 && (e->shape[1] == 0 || e->shape[1] > (1u << 24)))) return "tensor shape";
        if (e->dtype != VZ_DT_F32 && (e->ndim != 2 || e->shape[1] % VZ_GROUP)) return "quantised tensor shape";
        if (e->offset < m->h.data_offset || e->offset % 64 || e->nbytes > fsize || e->offset > fsize - e->nbytes) return "tensor data outside the file";
        if (e->nbytes < ent_need(e)) return "tensor size smaller than its shape";
    }
    return NULL;
}

/* tensor idx must be [M] (K == 0) or [M][K]; f32_only: norms, biases, router vectors */
static int shape_is(const vz_llm *m, int idx, uint64_t M, uint64_t K, int f32_only) {
    if (idx < 0) return 1;
    const vzm_entry *e = &m->ents[idx];
    if (e->shape[0] != M || (K ? (e->ndim != 2 || e->shape[1] != K) : e->ndim != 1)) return 0;
    return !f32_only || e->dtype == VZ_DT_F32;
}

static const char *validate_roles(const vz_llm *m) {
    const vzm_header *h = &m->h;
    const uint64_t d = h->d_model, qd = (uint64_t)h->n_heads * h->head_dim, kvd = (uint64_t)h->n_kv * h->head_dim;
    const uint64_t ff = h->d_ff, eff = h->exp_ff;
    for (int l = 0; l < (int)h->n_layers; l++) {
        const int *t = m->lt[l];
        if (!shape_is(m, t[T_ATTN_NORM], d, 0, 1) || !shape_is(m, t[T_FFN_NORM], d, 0, 1)) return "norm shape";
        if (!shape_is(m, t[T_WQ], qd, d, 0) || !shape_is(m, t[T_WK], kvd, d, 0) || !shape_is(m, t[T_WV], kvd, d, 0) || !shape_is(m, t[T_WO], d, qd, 0)) return "attention matrix shape";
        if (!shape_is(m, t[T_BQ], qd, 0, 1) || !shape_is(m, t[T_BK], kvd, 0, 1) || !shape_is(m, t[T_BV], kvd, 0, 1)) return "bias shape";
        if (!shape_is(m, t[T_QNORM], qd, 0, 1) || !shape_is(m, t[T_KNORM], kvd, 0, 1)) return "q/k norm shape";
        if (m->E) { if (!shape_is(m, t[T_ROUTER], m->E, d, 0)) return "router shape"; }
        else if (!shape_is(m, t[T_GATE], ff, d, 0) || !shape_is(m, t[T_UP], ff, d, 0) || !shape_is(m, t[T_DOWN], d, ff, 0)) return "MLP shape";
        for (int e = 0; e < m->E; e++) {
            const int *x = &m->ex[((size_t)l * m->E + e) * E_N];
            if (!shape_is(m, x[E_GATE], eff, d, 0) || !shape_is(m, x[E_UP], eff, d, 0) || !shape_is(m, x[E_DOWN], d, eff, 0)) return "expert shape";
        }
    }
    if (!shape_is(m, m->t_embd, h->vocab, d, 0) || !shape_is(m, m->t_head, h->vocab, d, 0) || !shape_is(m, m->t_norm, d, 0, 1)) return "embedding / head shape";
    if (m->ents[m->t_embd].dtype == VZ_DT_MXFP4 || m->ents[m->t_head].dtype == VZ_DT_MXFP4) return "MXFP4 embedding / head (unsupported)";
    return NULL;
}

static void fail(vz_llm *m, const char *msg) { fprintf(stderr, "vz_llm: %s\n", msg); vz_llm_close(m); }

vz_llm *vz_llm_open_ex(const char *path, int mode, int max_seq, int io_threads, int ring, int lazy) {
    vz_llm *m = calloc(1, sizeof *m);
    pthread_mutex_init(&m->stmu, NULL);
    m->mode = mode; m->max_seq = max_seq; m->fd_direct = -1; m->expert_par = getenv("VZ_EXPERT_PAR") ? atoi(getenv("VZ_EXPERT_PAR")) : 1;
    m->fd = open(path, O_RDONLY);
    if (m->fd < 0) { perror("vz_llm open"); free(m); return NULL; }
    if (pread(m->fd, &m->h, sizeof m->h, 0) != sizeof m->h || m->h.magic != VZM1_MAGIC || m->h.version != 1) {
        fprintf(stderr, "vz_llm: not a VZM v1 file\n"); close(m->fd); free(m); return NULL;
    }
    if ((m->h.arch < 1 || m->h.arch > 3) || m->h.group != VZ_GROUP || m->h.n_experts > 256) {
        fprintf(stderr, "vz_llm: unsupported arch %u / group %u\n", m->h.arch, m->h.group);
        close(m->fd); free(m); return NULL;
    }
    const uint64_t fsz0 = (uint64_t)lseek(m->fd, 0, SEEK_END);
    {
        const char *why = validate_header(&m->h, fsz0);
        if (why) { fprintf(stderr, "vz_llm: invalid VZM header (%s)\n", why); close(m->fd); free(m); return NULL; }
    }
    const int L = (int)m->h.n_layers, E = (int)m->h.n_experts;
    m->E = E;
    m->ents = malloc(sizeof(vzm_entry) * m->h.n_tensors);
    if (pread(m->fd, m->ents, sizeof(vzm_entry) * m->h.n_tensors, ALIGN) != (ssize_t)(sizeof(vzm_entry) * m->h.n_tensors)) {
        fail(m, "short tensor table"); return NULL;
    }
    {
        const char *why = validate_entries(m, fsz0);
        if (why) { char e[160]; snprintf(e, sizeof e, "invalid VZM tensor table (%s)", why); fail(m, e); return NULL; }
    }
    /* required tensors per architecture */
    int req[T_NLAYER] = {0};
    req[T_WQ] = req[T_WK] = req[T_WV] = req[T_WO] = 1;
    if (m->h.norm_type == 0) req[T_ATTN_NORM] = req[T_FFN_NORM] = 1;   /* LayerNorm without affine: no weights */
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
    if (m->t_embd < 0 || (m->t_norm < 0 && m->h.norm_type == 0) || m->t_head < 0) { fail(m, "missing global tensors"); return NULL; }
    {
        const char *why = validate_roles(m);
        if (why) { char e[160]; snprintf(e, sizeof e, "invalid VZM tensor (%s)", why); fail(m, e); return NULL; }
    }
    m->glob_off = m->h.data_offset;
    m->glob_len = m->lay_off[0] - m->glob_off;

    off_t fsize = lseek(m->fd, 0, SEEK_END);
    if (mode == VZ_MODE_RAM) {
        m->all = big_alloc(up4k(fsize));
        if (!m->all) { fail(m, "cannot allocate RAM for the whole model (use stream mode)"); return NULL; }
        if (read_full(m->fd, m->all, fsize, 0)) { fail(m, "read error while loading the model into RAM"); return NULL; }
        m->st[S_BYTES] = (double)fsize;
        m->st[S_RESIDENT] = (double)fsize;
        m->embd = resolve(m, m->t_embd, m->all);
        if (m->t_norm >= 0) m->norm = resolve(m, m->t_norm, m->all);
        m->head = resolve(m, m->t_head, m->all);
    } else {
        m->fd_direct = open(path, O_RDONLY | O_DIRECT);
        if (m->fd_direct < 0) { perror("vz_llm O_DIRECT"); fail(m, "cannot open with O_DIRECT"); return NULL; }
        /* globals are loaded tensor by tensor so the embedding table can stay on disk (planner) */
        const vzm_entry *eh = &m->ents[m->t_head], *ee = &m->ents[m->t_embd];
        if (m->t_norm >= 0) {
            const vzm_entry *en = &m->ents[m->t_norm];
            uint8_t *pn = load_region(m, en->offset, en->nbytes, &m->gbuf_norm);
            if (!pn) { fail(m, "cannot load the output norm"); return NULL; }
            m->norm = resolve(m, m->t_norm, pn - en->offset);
        }
        uint8_t *ph = load_region(m, eh->offset, eh->nbytes, &m->gbuf_head);
        if (!ph) { fail(m, "cannot load the output head"); return NULL; }
        m->head = resolve(m, m->t_head, ph - eh->offset);
        if (m->h.tie) m->embd = m->head;
        else if (!lazy) {
            uint8_t *pe = load_region(m, ee->offset, ee->nbytes, &m->gbuf_embd);
            if (!pe) { fail(m, "cannot load the embedding table"); return NULL; }
            m->embd = resolve(m, m->t_embd, pe - ee->offset);
        }
        m->embd_res = m->h.tie || !lazy;
        m->rowbuf = aligned_alloc(ALIGN, up4k((size_t)m->h.d_model * 4) + 2 * ALIGN);
        m->R = ring > 1 ? ring : 2;
        m->nio = io_threads > 0 ? (io_threads < 32 ? io_threads : 32) : 2;
        m->dres = calloc(L, sizeof(uint8_t *));
        m->dres_want = calloc(L, sizeof(int));
        m->sorder = malloc(sizeof(int) * L);
        m->n_sorder = L;
        for (int l = 0; l < L; l++) m->sorder[l] = l;
        m->ld_reads = calloc(L, 8); m->ld_bytes = calloc(L, 8); m->le_reads = calloc(L, 8); m->le_bytes = calloc(L, 8);
        m->le_hits = calloc(L, 8); m->le_miss = calloc(L, 8); m->le_load_s = calloc(L, 8); m->ld_load_s = calloc(L, 8);
        m->slot = calloc(m->R, sizeof(uint8_t *));
        m->ready = malloc(sizeof(long) * m->R);
        m->stripes = calloc(m->R, sizeof(int));
        for (int i = 0; i < m->R; i++) { m->slot[i] = big_alloc(m->max_lay); m->ready[i] = -1; }
        m->st[S_MEM_RING] = (double)m->R * m->max_lay;
        pthread_mutex_init(&m->mu, NULL);
        pthread_cond_init(&m->cv, NULL);
        if (!lazy) io_start(m);            /* lazy: start streaming only once a plan is set (or at first use) */
        if (E) vz_llm_set_expert_cache(m, lazy ? 1 : E);   /* lazy: minimal cache until a plan is set */
        m->st[S_RESIDENT] = m->st[S_MEM_GLOBAL] + m->st[S_MEM_RING] + m->st[S_MEM_DENSE] + m->st[S_MEM_EXPERT];
    }
    const size_t kv = (size_t)L * max_seq * m->h.n_kv * m->h.head_dim;
    (void)kv;
    m->kv_type = VZ_KV_F32; m->kv_page = 64;
    m->kv_npages = (max_seq + m->kv_page - 1) / m->kv_page;
    m->kpg = calloc((size_t)L * m->kv_npages, sizeof(uint8_t *));
    m->vpg = calloc((size_t)L * m->kv_npages, sizeof(uint8_t *));
    m->st[S_KV] = 0;
    return m;
}

static void expert_cache_alloc(vz_llm *m, const int *per_layer, int total) {
    const int L = (int)m->h.n_layers;
    for (int i = 0; i < m->n_eslots; i++) big_free(m->eslot[i]);
    free(m->eslot); free(m->eslot_key); free(m->eslot_tick); free(m->key_slot); free(m->pl_lo); free(m->pl_hi);
    free(m->eslot_loading); free(m->eslot_pref);
    m->eslot_loading = calloc(total, sizeof(int));
    m->eslot_pref = calloc(total, sizeof(int));
    m->n_eslots = total;
    m->eslot = malloc(sizeof(uint8_t *) * total);
    m->eslot_key = malloc(sizeof(int) * total);
    m->eslot_tick = calloc(total, sizeof(long));
    for (int i = 0; i < total; i++) { m->eslot[i] = big_alloc(m->max_ex); m->eslot_key[i] = -1; }
    const int nk = L * m->E;
    m->key_slot = malloc(sizeof(int) * nk);
    for (int i = 0; i < nk; i++) m->key_slot[i] = -1;
    m->pl_lo = malloc(sizeof(int) * L); m->pl_hi = malloc(sizeof(int) * L);
    int c = 0;
    for (int l = 0; l < L; l++) {
        if (per_layer) { m->pl_lo[l] = c; c += per_layer[l]; m->pl_hi[l] = c; }
        else { m->pl_lo[l] = 0; m->pl_hi[l] = total; }       /* one shared LRU */
    }
    m->st[S_MEM_EXPERT] = (double)total * m->max_ex;
    m->st[S_RESIDENT] = m->st[S_MEM_GLOBAL] + m->st[S_MEM_RING] + m->st[S_MEM_DENSE] + m->st[S_MEM_EXPERT];
}

vz_llm *vz_llm_open(const char *path, int mode, int max_seq, int io_threads, int ring) {
    return vz_llm_open_ex(path, mode, max_seq, io_threads, ring, 0);
}

void vz_llm_set_expert_cache(vz_llm *m, int slots) {
    if (!m->E || m->mode != VZ_MODE_STREAM) return;
    if (slots < 1) slots = 1;
    const int L = (int)m->h.n_layers;
    if (slots >= L) {                       /* even per-layer partition, remainder to the first layers */
        int *pl = malloc(sizeof(int) * L);
        for (int l = 0; l < L; l++) pl[l] = slots / L + (l < slots % L);
        expert_cache_alloc(m, pl, slots);
        free(pl);
    } else {
        expert_cache_alloc(m, NULL, slots);
    }
}

/* ---- phase 8: memory budget guard ---- */

static size_t kv_pos_bytes(const vz_llm *m);
static double kv_reserved_bytes(const vz_llm *m) {
    const int pos = m->kv_reserve > 0 ? m->kv_reserve : m->max_seq;
    const double reserved = 2.0 * m->h.n_layers * (double)pos * kv_pos_bytes(m);
    return reserved > m->kv_alloc ? reserved : m->kv_alloc;
}

/* engine-managed memory: globals + ring + resident dense + expert cache + bounce + KV reservation */
static uint64_t engine_mem(const vz_llm *m) {
    return (uint64_t)(m->st[S_MEM_GLOBAL] + m->st[S_MEM_RING] + m->st[S_MEM_DENSE] + m->st[S_MEM_EXPERT] +
                      (m->bounce ? (double)m->max_lay : 0.0) + kv_reserved_bytes(m) + m->kv_alloc_other);
}

/* refuse an allocation that would exceed the limit; records the reason */
static int mem_check(vz_llm *m, double add, const char *what) {
    if (!m->mem_limit) return 0;
    const double used = (double)engine_mem(m);
    if (used + add <= (double)m->mem_limit) return 0;
    snprintf(m->last_err, sizeof m->last_err, "refused: %s needs %.1f MB, engine uses %.1f MB of its %.1f MB limit",
             what, add / 1048576.0, used / 1048576.0, m->mem_limit / 1048576.0);
    m->st[S_REFUSALS] += 1;
    return -1;
}

void vz_llm_set_mem_limit(vz_llm *m, uint64_t bytes) { m->mem_limit = bytes; }
/* KV positions the caller's budget reserves; forwards beyond it are refused. The KV array is allocated
 * lazily by the OS (calloc), so physical memory follows the positions actually written. */
int vz_llm_set_kv_reserve(vz_llm *m, int positions) {
    if (positions < 1 || positions > m->max_seq) return -1;
    const int old = m->kv_reserve;
    m->kv_reserve = positions;
    if (m->mem_limit && engine_mem(m) > m->mem_limit) {
        m->kv_reserve = old;
        snprintf(m->last_err, sizeof m->last_err, "refused: KV reservation of %d positions exceeds the engine limit", positions);
        m->st[S_REFUSALS] += 1;
        return -3;
    }
    return 0;
}
uint64_t vz_llm_engine_mem(const vz_llm *m) { return engine_mem(m); }
const char *vz_llm_last_error(const vz_llm *m) { return m->last_err; }
double vz_llm_io_retries(void) { return (double)g_io_retries; }

int vz_llm_set_plan(vz_llm *m, const int *dense_resident, const int *expert_slots, int embd_resident) {
    if (m->mode != VZ_MODE_STREAM) return -1;
    const int L = (int)m->h.n_layers;
    if (m->E && expert_slots) for (int l = 0; l < L; l++) if (expert_slots[l] < 1) return -2;
    if (m->mem_limit) {               /* projected memory of the whole plan, checked BEFORE allocating */
        double proj = m->st[S_MEM_GLOBAL] + kv_reserved_bytes(m), streamed = 0;
        for (int l = 0; l < L; l++) {
            if (dense_resident && dense_resident[l]) proj += (double)m->lay_len[l]; else streamed = 1;
        }
        if (streamed) proj += (double)m->R * m->max_lay;
        if (m->E) {
            double sl = 0;
            if (expert_slots) for (int l = 0; l < L; l++) sl += expert_slots[l]; else sl = m->n_eslots;
            proj += sl * (double)m->max_ex;
        }
        if (!m->h.tie && embd_resident && !m->gbuf_embd) proj += (double)m->ents[m->t_embd].nbytes;
        if (!m->h.tie && !embd_resident && m->gbuf_embd) proj -= (double)m->ents[m->t_embd].nbytes;
        if (proj > (double)m->mem_limit) {
            snprintf(m->last_err, sizeof m->last_err, "refused: plan needs %.1f MB, engine limit is %.1f MB",
                     proj / 1048576.0, m->mem_limit / 1048576.0);
            m->st[S_REFUSALS] += 1;
            return -3;
        }
    }
    big_free(m->bounce); m->bounce = NULL;
    pf_drain(m);
    io_stop(m);
    m->n_sorder = 0;
    for (int l = 0; l < L; l++) {
        const int want = dense_resident ? (dense_resident[l] != 0) : 0;
        if (!want && m->dres[l]) {                 /* evict */
            big_free(m->dres[l]); m->dres[l] = NULL;
            m->st[S_MEM_DENSE] -= (double)m->lay_len[l];
        }
        m->dres_want[l] = want;
        if (!want) m->sorder[m->n_sorder++] = l;
    }
    /* ring is only needed while at least one layer is streamed */
    if (!m->n_sorder && m->slot[0]) {
        for (int i = 0; i < m->R; i++) { big_free(m->slot[i]); m->slot[i] = NULL; }
        m->st[S_MEM_RING] = 0;
    } else if (m->n_sorder && !m->slot[0]) {
        for (int i = 0; i < m->R; i++) m->slot[i] = big_alloc(m->max_lay);
        m->st[S_MEM_RING] = (double)m->R * m->max_lay;
    }
    if (m->E && expert_slots) {
        int total = 0;
        for (int l = 0; l < L; l++) total += expert_slots[l];
        expert_cache_alloc(m, expert_slots, total);
    }
    if (!m->h.tie) {
        if (!embd_resident && m->gbuf_embd) {
            big_free(m->gbuf_embd); m->gbuf_embd = NULL;
            m->st[S_MEM_GLOBAL] -= (double)up4k(m->ents[m->t_embd].offset + m->ents[m->t_embd].nbytes) -
                                   (double)(m->ents[m->t_embd].offset / ALIGN * ALIGN);
            m->embd_res = 0;
        } else if (embd_resident && !m->gbuf_embd) {
            const vzm_entry *ee = &m->ents[m->t_embd];
            uint8_t *pe = load_region(m, ee->offset, ee->nbytes, &m->gbuf_embd);
            if (pe) {                          /* on failure the table stays on disk (rows read per token) */
                m->embd = resolve(m, m->t_embd, pe - ee->offset);
                m->embd_res = 1;
            }
        }
    }
    m->st[S_RESIDENT] = m->st[S_MEM_GLOBAL] + m->st[S_MEM_RING] + m->st[S_MEM_DENSE] + m->st[S_MEM_EXPERT];
    io_start(m);
    return 0;
}

/* ---- phase 8: runtime monitor, online trace, partition resize without flushing the cache ---- */

int vz_llm_monitor(const vz_llm *m, double *layer /* [L][8] */, double *global /* [8] */) {
    const int L = (int)m->h.n_layers;
    ST_LOCK(m);
    for (int l = 0; l < L && layer; l++) {
        double *o = layer + (size_t)l * 8;
        o[0] = m->le_hits ? m->le_hits[l] : 0;   o[1] = m->le_miss ? m->le_miss[l] : 0;
        o[2] = m->le_bytes ? m->le_bytes[l] : 0; o[3] = m->le_load_s ? m->le_load_s[l] : 0;
        o[4] = m->ld_reads ? m->ld_reads[l] : 0; o[5] = m->ld_bytes ? m->ld_bytes[l] : 0;
        o[6] = m->ld_load_s ? m->ld_load_s[l] : 0;
        o[7] = (m->pl_lo && m->E) ? m->pl_hi[l] - m->pl_lo[l] : 0;
    }
    ST_UNLOCK(m);
    if (global) {
        global[0] = m->rd_lat_sum; global[1] = m->rd_n; global[2] = m->rd_lat_max;
        global[3] = m->kv_used; global[4] = 2.0 * m->h.n_layers * (double)kv_pos_bytes(m);
        global[5] = m->max_seq; global[6] = m->dres_want ? 0 : 0; global[7] = m->tr_n;
        if (m->dres_want) for (int l = 0; l < L; l++) global[6] += m->dres_want[l];
    }
    return L;
}

void vz_llm_monitor_reset(vz_llm *m) {
    const int L = (int)m->h.n_layers;
    if (m->le_hits) for (int l = 0; l < L; l++) m->le_hits[l] = m->le_miss[l] = m->le_load_s[l] = m->ld_load_s[l] = 0;
    m->rd_lat_sum = m->rd_lat_max = m->rd_n = 0;
}

int vz_llm_trace_enable(vz_llm *m, int cap) {
    free(m->tr); m->tr = NULL; m->tr_n = m->tr_head = 0;
    if (cap <= 0 || !m->E) return 0;
    m->tr_cap = cap;
    m->tr = calloc((size_t)cap * m->h.n_layers * m->h.top_k, sizeof(int16_t));
    return m->tr ? 0 : -1;
}

/* copy the recorded selections (oldest first) into out [n][L][K]; returns n and clears the trace */
int vz_llm_trace_read(vz_llm *m, int16_t *out, int max_tokens) {
    if (!m->tr) return 0;
    const size_t per = (size_t)m->h.n_layers * m->h.top_k;
    const int n = m->tr_n < max_tokens ? m->tr_n : max_tokens;
    const int start = (m->tr_head - n + m->tr_cap) % m->tr_cap;
    for (int i = 0; i < n; i++) memcpy(out + (size_t)i * per, m->tr + (size_t)((start + i) % m->tr_cap) * per, per * 2);
    m->tr_n = 0;
    return n;
}

/* Change the number of expert slots of every layer WITHOUT discarding cached experts: each layer keeps its
 * most recently used entries (slot buffers are moved, not copied); shrinking frees buffers, growing adds
 * empty ones. Returns 0, or -1 if not applicable. */
int vz_llm_resize_experts(vz_llm *m, const int *new_slots) {
    if (m->mode != VZ_MODE_STREAM || !m->E || !m->pl_lo) return -1;
    const int L = (int)m->h.n_layers;
    for (int l = 0; l < L; l++) if (new_slots[l] < 1) return -2;
    int total = 0;
    for (int l = 0; l < L; l++) total += new_slots[l];
    if (total > m->n_eslots && mem_check(m, (double)(total - m->n_eslots) * m->max_ex, "expert-cache growth")) return -3;
    pf_drain(m);
    uint8_t **es = malloc(sizeof(uint8_t *) * total);
    int *ek = malloc(sizeof(int) * total), *ld = calloc(total, sizeof(int)), *pr = calloc(total, sizeof(int));
    long *tk = calloc(total, sizeof(long));
    int *lo = malloc(sizeof(int) * L), *hi = malloc(sizeof(int) * L);
    int c = 0;
    for (int l = 0; l < L; l++) {
        const int a = m->pl_lo[l], b = m->pl_hi[l], n_old = b - a;
        int *ord = malloc(sizeof(int) * (n_old > 0 ? n_old : 1));
        for (int i = 0; i < n_old; i++) ord[i] = a + i;
        for (int i = 1; i < n_old; i++) {           /* most recently used (valid) first */
            int v = ord[i], j = i - 1;
            const long kv = m->eslot_key[v] >= 0 ? m->eslot_tick[v] : -1;
            while (j >= 0 && (m->eslot_key[ord[j]] >= 0 ? m->eslot_tick[ord[j]] : -1) < kv) { ord[j + 1] = ord[j]; j--; }
            ord[j + 1] = v;
        }
        lo[l] = c;
        for (int i = 0; i < new_slots[l]; i++, c++) {
            if (i < n_old) {
                const int o = ord[i];
                es[c] = m->eslot[o]; ek[c] = m->eslot_key[o]; tk[c] = m->eslot_tick[o]; pr[c] = m->eslot_pref[o];
                m->eslot[o] = NULL;
            } else {
                es[c] = big_alloc(m->max_ex); ek[c] = -1; tk[c] = 0;
            }
        }
        hi[l] = c;
        free(ord);
    }
    for (int i = 0; i < m->n_eslots; i++) {         /* buffers not carried over are freed */
        if (m->eslot[i]) { if (m->eslot_pref[i]) m->st[S_PF_WASTE] += (double)m->max_ex; big_free(m->eslot[i]); }
    }
    free(m->eslot); free(m->eslot_key); free(m->eslot_tick); free(m->eslot_loading); free(m->eslot_pref);
    free(m->pl_lo); free(m->pl_hi);
    m->eslot = es; m->eslot_key = ek; m->eslot_tick = tk; m->eslot_loading = ld; m->eslot_pref = pr;
    m->pl_lo = lo; m->pl_hi = hi; m->n_eslots = total;
    for (int i = 0; i < L * m->E; i++) m->key_slot[i] = -1;
    for (int i = 0; i < total; i++) if (ek[i] >= 0) m->key_slot[ek[i]] = i;
    m->st[S_MEM_EXPERT] = (double)total * m->max_ex;
    m->st[S_RESIDENT] = m->st[S_MEM_GLOBAL] + m->st[S_MEM_RING] + m->st[S_MEM_DENSE] + m->st[S_MEM_EXPERT];
    return 0;
}

int vz_llm_preload(vz_llm *m) {
    if (m->mode != VZ_MODE_STREAM) return 0;
    int n = 0;
    for (int l = 0; l < (int)m->h.n_layers; l++)
        if (m->dres_want[l] && !m->dres[l]) { dense_load(m, l); n++; }
    return n;
}

int vz_llm_verify_resident(vz_llm *m) {
    if (m->mode != VZ_MODE_STREAM) return 0;
    int bad = 0;
    for (int l = 0; l < (int)m->h.n_layers; l++)
        if (m->dres[l]) bad += layer_verify(m, l, m->dres[l] - m->lay_off[l]);
    return bad;
}

void vz_llm_layer_stats(const vz_llm *m, double *dense_reads, double *dense_bytes, double *exp_reads, double *exp_bytes) {
    const int L = (int)m->h.n_layers;
    ST_LOCK(m);
    for (int l = 0; l < L; l++) {
        if (dense_reads) dense_reads[l] = m->ld_reads ? m->ld_reads[l] : 0;
        if (dense_bytes) dense_bytes[l] = m->ld_bytes ? m->ld_bytes[l] : 0;
        if (exp_reads) exp_reads[l] = m->le_reads ? m->le_reads[l] : 0;
        if (exp_bytes) exp_bytes[l] = m->le_bytes ? m->le_bytes[l] : 0;
    }
    ST_UNLOCK(m);
}

uint64_t vz_llm_layer_bytes(const vz_llm *m, int layer, uint64_t *expert_bytes) {
    if (expert_bytes) *expert_bytes = m->E ? m->max_ex : 0;
    return m->lay_len[layer];
}

void vz_llm_close(vz_llm *m) {
    if (!m) return;
    pf_stop_threads(m);
    free(m->pf_table); free(m->pf_pred); free(m->pf_npred); free(m->last_sel); free(m->pf_job_slot);
    free(m->eslot_loading); free(m->eslot_pref);
    if (m->mode == VZ_MODE_STREAM && m->slot) {
        io_stop(m);
        for (int i = 0; i < m->R; i++) big_free(m->slot[i]);
        free(m->slot); free(m->ready); free(m->stripes);
    }
    if (m->dres) for (int l = 0; l < (int)m->h.n_layers; l++) big_free(m->dres[l]);
    free(m->dres); free(m->dres_want); free(m->sorder);
    free(m->ld_reads); free(m->ld_bytes); free(m->le_reads); free(m->le_bytes);
    free(m->le_hits); free(m->le_miss); free(m->le_load_s); free(m->ld_load_s); free(m->tr); big_free(m->bounce);
    big_free(m->gbuf_norm); big_free(m->gbuf_head); big_free(m->gbuf_embd); free(m->rowbuf); free(m->pl_lo); free(m->pl_hi);
    for (int i = 0; i < m->n_eslots; i++) big_free(m->eslot[i]);
    free(m->eslot); free(m->eslot_key); free(m->eslot_tick); free(m->key_slot);
    if (m->fd_direct >= 0) close(m->fd_direct);
    if (m->fd >= 0) close(m->fd);
    big_free(m->all); free(m->glob); free(m->ents); free(m->lt); free(m->lay_off); free(m->lay_len);
    free(m->ex); free(m->ex_off); free(m->ex_len);
    if (m->kpg) for (int i = 0; i < (int)m->h.n_layers * m->kv_npages; i++) { big_free(m->kpg[i]); big_free(m->vpg[i]); }
    for (int sidx = 0; sidx < VZ_MAX_SESSIONS; sidx++)
        if (m->sess[sidx].kpg) {
            for (int i = 0; i < (int)m->h.n_layers * m->kv_npages; i++) { big_free(m->sess[sidx].kpg[i]); big_free(m->sess[sidx].vpg[i]); }
            free(m->sess[sidx].kpg); free(m->sess[sidx].vpg);
        }
    big_free(m->hot_buf); free(m->hot_ids); free(m->row_gnorm); big_free(m->hblk);
    free(m->kpg); free(m->vpg); free(m);
}

const vzm_header *vz_llm_header(const vz_llm *m) { return &m->h; }
void vz_llm_set_dump(vz_llm *m, vz_dump_fn fn, void *user) { m->dump = fn; m->dump_user = user; }

void vz_llm_set_expert_offload(vz_llm *m, vz_expert_offload_fn fn, void *user) {
    m->offload = fn; m->offload_user = user;
    memset(m->off_st, 0, sizeof m->off_st);
}

void vz_llm_set_expert_parallel(vz_llm *m, int on) { m->expert_par = on; }

void vz_llm_offload_stats(const vz_llm *m, double out[4]) { memcpy(out, m->off_st, sizeof m->off_st); }

int vz_llm_tensor(const vz_llm *m, const char *name, vz_tensor *out) {
    const int i = find(m, name);
    if (i < 0) return -1;
    if (m->mode != VZ_MODE_RAM) return -2;          /* v0: weights are bound from a RAM-resident model */
    *out = resolve(m, i, m->all);
    return 0;
}

/* ---- phase 10B: storage-streaming access for external executors (the VOID ISA runtime) ---- */
static void embd_row(vz_llm *m, int tok, float *out);
static int experts_acquire(vz_llm *m, int l, const int *ids, int n, const uint8_t **base);
static int kv_store(vz_llm *m, int l, int p, const float *k, const float *v);
static void attn_core(vz_llm *m, int l, const float *q, float *att, int T, int pos);
int vz_llm_tensor_index(const vz_llm *m, const char *name) { return find(m, name); }
int vz_llm_tensor_layer(const vz_llm *m, int idx) { return idx >= 0 && idx < (int)m->h.n_tensors ? m->ents[idx].layer : -2; }

int vz_llm_tensor_at(const vz_llm *m, int idx, const uint8_t *base, vz_tensor *out) {
    if (idx < 0 || idx >= (int)m->h.n_tensors || !base) return -1;
    *out = resolve(m, idx, base);
    return 0;
}

int vz_llm_global_tensor(const vz_llm *m, int idx, vz_tensor *out) {
    if (m->mode == VZ_MODE_RAM) return vz_llm_tensor_at(m, idx, m->all, out);
    if (idx == m->t_norm) { *out = m->norm; return 0; }
    if (idx == m->t_head) { if (m->head_mode) return -3; *out = m->head; return 0; }
    if (idx == m->t_embd) { if (!m->embd_res) return -4; *out = m->embd; return 0; }
    return -1;
}

const uint8_t *vz_llm_layer_acquire(vz_llm *m, int l) {
    if (l < 0 || l >= (int)m->h.n_layers) return NULL;
    return acquire_layer(m, l);
}

void vz_llm_layer_release(vz_llm *m, int l) { if (l >= 0 && l < (int)m->h.n_layers) release_layer(m, l); }

int vz_llm_stream_resync(vz_llm *m) {
    if (m->mode != VZ_MODE_STREAM) return 0;
    io_stop(m); m->io_err = 0; io_start(m);
    return 0;
}

int vz_llm_embed_rows(vz_llm *m, const int32_t *ids, int T, float *out) {
    const int d = (int)m->h.d_model;
    for (int t = 0; t < T; t++) {
        if (ids[t] < 0 || ids[t] >= (int)m->h.vocab) return -2;
        embd_row(m, ids[t], out + (size_t)t * d);
    }
    if (m->io_err) { snprintf(m->last_err, sizeof m->last_err, "I/O error reading embedding rows"); return -4; }
    return 0;
}

/* phase 10E: predictive expert prefetch for external executors. hint: after layer l produced the residual stream x
 * (one token), predict and start loading layer l+lookahead's experts (pre-gating / table, vz_llm_set_prefetch) — the
 * same call vz_llm_forward makes. observe: score the prediction made for layer l against the router's real choice
 * and remember it (table mode) — what moe_block does. Both are no-ops when prefetch is off. */
static void pf_issue(vz_llm *m, int l, const float *x);
int vz_llm_prefetch_hint(vz_llm *m, int l, const float *x, int T) {
    if (m->mode != VZ_MODE_STREAM || !m->pf_nth || T != 1 || l < 0 || l >= (int)m->h.n_layers) return 0;
    pf_issue(m, l, x);
    return 1;
}

void vz_llm_prefetch_observe(vz_llm *m, int l, const int *sel, int T) {
    if (!m->E || l < 0 || l >= (int)m->h.n_layers) return;
    const int K = (int)m->h.top_k, E = m->E;
    int cnt[256] = {0}, nneed = 0;
    for (int i = 0; i < T * K; i++) if (sel[i] >= 0 && sel[i] < E) cnt[sel[i]]++;
    for (int e = 0; e < E; e++) if (cnt[e]) nneed++;
    if (m->pf_pred && m->pf_npred[l] >= 0) {
        int hit = 0;
        for (int j = 0; j < m->pf_npred[l]; j++) hit += cnt[m->pf_pred[l * m->pf_topn + j]] > 0;
        m->st[S_PF_PRED_HIT] += hit; m->st[S_PF_PRED_TRUE] += nneed; m->st[S_PF_PRED_N] += m->pf_npred[l];
        m->pf_npred[l] = -1;
    }
    if (m->last_sel && T == 1) for (int k = 0; k < K; k++) m->last_sel[l * K + k] = sel[k];
}

/* phase 10E: the engine's KV cache (paged, F32 exact or INT8 approximate, memory-limit aware) for external
 * executors. kv_write stores T rows of post-RoPE k/v at pos..pos+T-1 (-5: beyond the KV reservation, -6: no memory
 * for a page; vz_llm_last_error says why); attention runs the engine's causal attention over it. */
int vz_llm_kv_write(vz_llm *m, int l, int pos, int T, const float *k, const float *v) {
    const int kvd = (int)(m->h.n_kv * m->h.head_dim);
    if (l < 0 || l >= (int)m->h.n_layers || pos < 0 || pos + T > m->max_seq) return -1;
    if (m->kv_reserve > 0 && pos + T > m->kv_reserve) {
        snprintf(m->last_err, sizeof m->last_err, "refused: context %d exceeds the KV reservation of %d positions", pos + T, m->kv_reserve);
        m->st[S_REFUSALS] += 1;
        return -5;
    }
    for (int t = 0; t < T; t++) {
        if (kv_store(m, l, pos + t, k + (size_t)t * kvd, v + (size_t)t * kvd)) return -6;
        if (pos + t + 1 > m->kv_used) m->kv_used = pos + t + 1;
    }
    return 0;
}

int vz_llm_attention(vz_llm *m, int l, const float *q, int T, int pos, float *out) {
    if (l < 0 || l >= (int)m->h.n_layers || pos < 0 || pos + T > m->max_seq) return -1;
    for (int p = 0; p <= pos + T - 1; p += m->kv_page)
        if (!m->kpg[(size_t)l * m->kv_npages + p / m->kv_page]) return -2;     /* positions never written */
    const double ta = now();
    attn_core(m, l, q, out, T, pos);
    m->st[S_ATTN] += now() - ta;
    return 0;
}

int vz_llm_expert_chunk(const vz_llm *m, int l) {
    if (!m->E) return 0;
    return m->mode == VZ_MODE_STREAM ? m->pl_hi[l] - m->pl_lo[l] : m->E;
}

int vz_llm_experts_acquire(vz_llm *m, int l, const int *ids, int n, const uint8_t **buf) {
    const uint8_t *base[256];
    if (n > 256 || !m->E) return -1;
    if (experts_acquire(m, l, ids, n, base)) return -2;
    for (int i = 0; i < n; i++) buf[i] = base[i] + m->ex_off[(size_t)l * m->E + ids[i]];
    return 0;
}

int vz_llm_expert_extent(const vz_llm *m, int l, int e, uint64_t *off, uint64_t *len) {
    if (!m->E || l < 0 || l >= (int)m->h.n_layers || e < 0 || e >= m->E) return -1;
    *off = m->ex_off[(size_t)l * m->E + e]; *len = m->ex_len[(size_t)l * m->E + e];
    return 0;
}

int vz_llm_expert_tensors(const vz_llm *m, int l, int e, const uint8_t *buf, int verify, vz_tensor out[3]) {
    uint64_t off, len;
    if (vz_llm_expert_extent(m, l, e, &off, &len)) return -1;
    const int *ix = m->ex + ((size_t)l * m->E + e) * E_N;
    const int which[3] = {E_GATE, E_UP, E_DOWN};
    for (int i = 0; i < 3; i++) {
        const vzm_entry *en = &m->ents[ix[which[i]]];
        if (verify && vzm_checksum(buf - off + en->offset, en->nbytes) != en->fnv64) return -3;
        out[i] = resolve(m, ix[which[i]], buf - off);
    }
    return 0;
}
void vz_llm_stats(const vz_llm *m, double out[VZ_NSTATS]) {
    ST_LOCK(m); memcpy(out, m->st, sizeof m->st); ST_UNLOCK(m);
    out[S_IO_RETRIES] = (double)g_io_retries;
}
void vz_llm_reset_stats(vz_llm *m) {
    double keep[VZ_NSTATS];
    memcpy(keep, m->st, sizeof keep);
    memset(m->st, 0, sizeof m->st);
    m->st[S_RESIDENT] = keep[S_RESIDENT]; m->st[S_KV] = keep[S_KV];
    m->st[S_MEM_GLOBAL] = keep[S_MEM_GLOBAL]; m->st[S_MEM_RING] = keep[S_MEM_RING];
    m->st[S_MEM_DENSE] = keep[S_MEM_DENSE]; m->st[S_MEM_EXPERT] = keep[S_MEM_EXPERT];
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

/* LayerNorm without learnable parameters (OLMo): (x - mean) / sqrt(var + eps), accumulated in double */
void vz_layernorm_noaffine(const float *x, int n, double eps, float *out) {
    double mu = 0, var = 0;
    for (int i = 0; i < n; i++) mu += x[i];
    mu /= n;
    for (int i = 0; i < n; i++) { const double dx = x[i] - mu; var += dx * dx; }
    const float inv = (float)(1.0 / sqrt(var / n + eps)), muf = (float)mu;
    for (int i = 0; i < n; i++) out[i] = (x[i] - muf) * inv;
}

static void norm_apply(const vz_llm *m, const float *x, const float *w, int n, float *out) {
    if (m->h.norm_type == 1) vz_layernorm_noaffine(x, n, m->h.rms_eps, out);
    else vz_rmsnorm(x, w, n, m->h.rms_eps, out);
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
static int experts_acquire(vz_llm *m, int l, const int *ids, int n, const uint8_t **base) {
    const int E = m->E;
    if (m->mode == VZ_MODE_RAM) { for (int i = 0; i < n; i++) base[i] = m->all; return 0; }
    int miss[256], slot_of[256], nmiss = 0;
    double lat[256];
    if (m->pf_nth) {                                 /* wait for in-flight prefetches into this layer */
        double tw = now();
        pthread_mutex_lock(&m->pfmu);
        for (;;) {
            int busy = 0;
            for (int c = m->pl_lo[l]; c < m->pl_hi[l]; c++) busy |= m->eslot_loading[c];
            if (!busy) break;
            pthread_cond_wait(&m->pfdone, &m->pfmu);
        }
        pthread_mutex_unlock(&m->pfmu);
        const double w = now() - tw;
        m->st[S_PF_WAIT] += w; m->st[S_IOWAIT] += w;
    }
    for (int i = 0; i < n; i++) {
        const int key = l * E + ids[i];
        int s = m->key_slot[key];
        if (s >= 0) {
            m->st[S_EXP_HIT] += 1; m->eslot_tick[s] = ++m->tick; slot_of[i] = s; m->le_hits[l] += 1;
            if (m->eslot_pref[s]) { m->st[S_PF_HIT] += 1; m->eslot_pref[s] = 0; }
            continue;
        }
        /* victim: least recently used slot, within this layer's partition of the cache, not holding
         * an expert of the current chunk. A single global LRU thrashes: a decode step touches
         * L*top_k experts in a fixed layer order, which evicts everything before it is reused. */
        int best = -1;
        const int c_lo = m->pl_lo[l], c_hi = m->pl_hi[l];
        for (int c = c_lo; c < c_hi; c++) {
            int k2 = m->eslot_key[c], inchunk = 0;
            for (int j = 0; j < n && k2 >= 0; j++) if (k2 == l * E + ids[j]) { inchunk = 1; break; }
            if (inchunk) continue;
            if (best < 0 || m->eslot_tick[c] < m->eslot_tick[best]) best = c;
        }
        if (best < 0) { fprintf(stderr, "vz_llm: expert cache too small for chunk\n"); abort(); }
        if (m->eslot_key[best] >= 0) m->key_slot[m->eslot_key[best]] = -1;
        if (m->eslot_pref[best]) { m->st[S_PF_WASTE] += (double)m->max_ex; m->eslot_pref[best] = 0; }
        m->eslot_key[best] = key; m->key_slot[key] = best; m->eslot_tick[best] = ++m->tick;
        slot_of[i] = best;
        miss[nmiss++] = i;
        m->st[S_EXP_MISS] += 1; m->le_miss[l] += 1;
    }
    double t0 = now();
    int rerr[256] = {0};
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nmiss < 8 ? (nmiss > 0 ? nmiss : 1) : 8)
    for (int j = 0; j < nmiss; j++) {
        const int i = miss[j];
        const size_t ke = (size_t)l * E + ids[i];
        const double r0 = now();
        rerr[j] = read_full(m->fd_direct, m->eslot[slot_of[i]], m->ex_len[ke], (off_t)m->ex_off[ke]);
        lat[j] = now() - r0;
    }
    int failed = 0;
    for (int j = 0; j < nmiss; j++)
        if (rerr[j]) {                       /* never leave a slot claiming an expert it does not hold */
            const int sl = slot_of[miss[j]];
            m->key_slot[m->eslot_key[sl]] = -1; m->eslot_key[sl] = -1;
            failed = 1;
        }
    if (failed) { snprintf(m->last_err, sizeof m->last_err, "I/O error while reading experts of layer %d", l); return -2; }
    for (int j = 0; j < nmiss; j++) {
        m->rd_lat_sum += lat[j]; m->rd_n += 1;
        if (lat[j] > m->rd_lat_max) m->rd_lat_max = lat[j];
    }
    for (int j = 0; j < nmiss; j++) {
        const double b = (double)m->ex_len[(size_t)l * E + ids[miss[j]]];
        ST_LOCK(m);
        m->st[S_EXP_BYTES] += b;
        m->st[S_BYTES] += b;
        m->le_bytes[l] += b; m->le_reads[l] += 1;
        ST_UNLOCK(m);
    }
    const double dt = now() - t0;
    m->le_load_s[l] += dt;
    m->st[S_EXP_LOAD] += dt;
    m->st[S_IOWAIT] += dt;
    for (int i = 0; i < n; i++) base[i] = m->eslot[slot_of[i]] - m->ex_off[(size_t)l * E + ids[i]];
    return 0;
}

static int moe_block(vz_llm *m, int l, const uint8_t *lbase, const float *xn, int T, float *out) {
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
    if (m->pf_pred && m->pf_npred[l] >= 0) {         /* score the prediction made for this layer */
        int hit = 0;
        for (int j = 0; j < m->pf_npred[l]; j++) hit += cnt[m->pf_pred[l * m->pf_topn + j]] > 0;
        m->st[S_PF_PRED_HIT] += hit; m->st[S_PF_PRED_TRUE] += nneed; m->st[S_PF_PRED_N] += m->pf_npred[l];
        m->pf_npred[l] = -1;
    }
    if (m->last_sel && T == 1) for (int k = 0; k < K; k++) m->last_sel[l * K + k] = sel[k];
    if (m->tr)                                       /* online trace: selections of every token */
        for (int t = 0; t < T; t++) {
            int16_t *dst = m->tr + ((size_t)((m->tr_base + t) % m->tr_cap) * h->n_layers + l) * K;
            for (int k = 0; k < K; k++) dst[k] = (int16_t)sel[t * K + k];
        }
    memset(out, 0, sizeof(float) * T * d);
    if (m->offload) {
        /* near-data path: the device owns the expert weights; only the normalised activations, the routing
         * (expert ids, token index, gate weight per assignment) go to it, and the reduced output comes back.
         * Assignments are ordered by expert id, then token: the device must reduce in this order so that the
         * result is bit-identical to the local path below. On any device error the local path runs. */
        int *a_tok = malloc(sizeof(int) * T * K), *a_cnt = malloc(sizeof(int) * nneed);
        float *a_w = malloc(sizeof(float) * T * K);
        int na = 0;
        for (int i = 0; i < nneed; i++) {
            a_cnt[i] = 0;
            for (int t = 0; t < T; t++)
                for (int k = 0; k < K; k++)
                    if (sel[t * K + k] == needed[i]) { a_tok[na] = t; a_w[na] = wsel[t * K + k]; na++; a_cnt[i]++; }
        }
        const int rc = m->offload(m->offload_user, l, nneed, needed, a_cnt, a_tok, a_w, xn, T, d, out);
        m->off_st[0] += 1;
        m->off_st[2] += (double)T * d * 4 + (double)na * 8 + (double)nneed * 8;
        m->off_st[3] += (double)T * d * 4;
        free(a_tok); free(a_cnt); free(a_w);
        if (rc == 0) { free(rl); free(sel); free(wsel); return 0; }
        m->off_st[1] += 1;
        memset(out, 0, sizeof(float) * T * d);
    }
    float *X = malloc(sizeof(float) * T * d), *g = malloc(sizeof(float) * (size_t)T * ff),
          *u = malloc(sizeof(float) * (size_t)T * ff), *y = malloc(sizeof(float) * T * d);
    int *tok = malloc(sizeof(int) * T * K);
    float *tw = malloc(sizeof(float) * T * K);
    const int chunk = m->mode == VZ_MODE_STREAM ? m->pl_hi[l] - m->pl_lo[l] : nneed;
    for (int c0 = 0; c0 < nneed; c0 += chunk) {
        const int nc = nneed - c0 < chunk ? nneed - c0 : chunk;
        const uint8_t *base[256];
        if (experts_acquire(m, l, needed + c0, nc, base)) {
            free(rl); free(sel); free(wsel); free(X); free(g); free(u); free(y); free(tok); free(tw);
            return -2;
        }
        if (m->expert_par && T <= 16 && nc > 1) {
            /* phase 8.1: expert-parallel execution for small T (decode). Each expert runs on one thread with the
             * single-threaded kernel (nested OpenMP regions are serialised); the per-row arithmetic is the same
             * as the row-parallel kernel, and the reduction below keeps the serial order -> bit-identical. */
            int st0[257], ne_tok[256];
            st0[0] = 0;
            for (int ci = 0; ci < nc; ci++) {
                const int e = needed[c0 + ci];
                int n = 0;
                for (int t = 0; t < T; t++)
                    for (int k = 0; k < K; k++)
                        if (sel[t * K + k] == e) { tok[st0[ci] + n] = t; tw[st0[ci] + n] = wsel[t * K + k]; n++; }
                ne_tok[ci] = n; st0[ci + 1] = st0[ci] + n;
                m->st[S_EXP_TOUCHED] += (double)m->ex_len[(size_t)l * E + e];
            }
            const int na = st0[nc];
            float *PX = malloc(sizeof(float) * (size_t)na * d), *PG = malloc(sizeof(float) * (size_t)na * ff),
                  *PU = malloc(sizeof(float) * (size_t)na * ff), *PY = malloc(sizeof(float) * (size_t)na * d);
            const double t0 = now();
            #pragma omp parallel for schedule(dynamic, 1)
            for (int ci = 0; ci < nc; ci++) {
                const int e = needed[c0 + ci], n = ne_tok[ci];
                const int *ix = m->ex + ((size_t)l * E + e) * E_N;
                vz_tensor Wg = resolve(m, ix[E_GATE], base[ci]), Wu = resolve(m, ix[E_UP], base[ci]),
                          Wd = resolve(m, ix[E_DOWN], base[ci]);
                float *x = PX + (size_t)st0[ci] * d, *gg = PG + (size_t)st0[ci] * ff, *uu = PU + (size_t)st0[ci] * ff;
                for (int j = 0; j < n; j++) memcpy(x + (size_t)j * d, xn + (size_t)tok[st0[ci] + j] * d, sizeof(float) * d);
                vz_matmul(&Wg, x, n, gg);
                vz_matmul(&Wu, x, n, uu);
                for (size_t i = 0; i < (size_t)n * ff; i++) { float a = gg[i]; gg[i] = a / (1.f + expf(-a)) * uu[i]; }
                vz_matmul(&Wd, gg, n, PY + (size_t)st0[ci] * d);
            }
            m->st[S_MATMUL] += now() - t0;
            for (int j = 0; j < na; j++)
                for (int i = 0; i < d; i++) out[(size_t)tok[j] * d + i] += tw[j] * PY[(size_t)j * d + i];
            free(PX); free(PG); free(PU); free(PY);
            continue;
        }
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
            dump(m, "exp_x", l * 1024 + e, X, (int64_t)n * d);   /* input of expert e's w_gate / w_up (calibration) */
            mm(m, &Wg, X, n, g);
            mm(m, &Wu, X, n, u);
            for (size_t i = 0; i < (size_t)n * ff; i++) { float a = g[i]; g[i] = a / (1.f + expf(-a)) * u[i]; }
            dump(m, "exp_h", l * 1024 + e, g, (int64_t)n * ff);   /* input of expert e's w_down; layer field = l*1024+e */
            mm(m, &Wd, g, n, y);
            for (int j = 0; j < n; j++)
                for (int i = 0; i < d; i++) out[(size_t)tok[j] * d + i] += tw[j] * y[(size_t)j * d + i];
        }
    }
    free(rl); free(sel); free(wsel); free(X); free(g); free(u); free(y); free(tok); free(tw);
    return 0;
}

/* ------------------------------------------------------------------ embedding rows */

/* read bytes [off, off+n) (n <= 2*ALIGN) through an aligned O_DIRECT window into dst */
static void read_small(vz_llm *m, uint8_t *win, uint64_t off, size_t n, void *dst) {
    const uint64_t a = off / ALIGN * ALIGN, e = up4k(off + n);
    if (read_full(m->fd_direct, win, e - a, (off_t)a)) { m->io_err = 1; memset(dst, 0, n); return; }
    memcpy(dst, win + (off - a), n);
    ST_LOCK(m);
    m->st[S_BYTES] += (double)(e - a);
    ST_UNLOCK(m);
    m->st[S_EMB_BYTES] += (double)(e - a);
}

static void embd_row(vz_llm *m, int tok, float *out) {
    if (m->mode == VZ_MODE_RAM || m->embd_res) { vz_dequant_row(&m->embd, tok, out); return; }
    /* embedding table not resident: read only this token's row (codes + its scales/mins) */
    const vzm_entry *e = &m->ents[m->t_embd];
    const int K = (int)e->shape[1], M = (int)e->shape[0], G = K / VZ_GROUP;
    uint8_t *win = m->rowbuf;
    const size_t rowb = e->dtype == VZ_DT_F32 ? (size_t)K * 4 : e->dtype == VZ_DT_Q8 ? (size_t)K : (size_t)K / 2;
    uint8_t codes[16384];
    uint16_t sc[512], mn[512];
    if (rowb > sizeof codes || G > 512) { fprintf(stderr, "vz_llm: embedding row too large\n"); abort(); }
    read_small(m, win, e->offset + (uint64_t)tok * rowb, rowb, codes);
    vz_tensor r = {e->dtype, 1, K, codes, NULL, NULL, NULL};
    if (e->dtype != VZ_DT_F32) {
        /* same layout as vz_tensor_from_blob: [codes M*rowb | pad64][scales f16 M*G | pad64][mins f16 M*G] */
        const uint64_t nw = (uint64_t)M * rowb, off_s = (nw + 63) & ~63ull;
        const uint64_t off_m = off_s + (((uint64_t)M * G * 2 + 63) & ~63ull);
        read_small(m, win, e->offset + off_s + (uint64_t)tok * G * 2, (size_t)G * 2, sc);
        read_small(m, win, e->offset + off_m + (uint64_t)tok * G * 2, (size_t)G * 2, mn);
        r.scale = sc; r.mins = mn;
    }
    vz_dequant_row(&r, 0, out);
}

static int layer_verify(const vz_llm *m, int l, const uint8_t *base) {
    int bad = 0;
    for (int k = 0; k < T_NLAYER; k++) {
        const int i = m->lt[l][k];
        if (i < 0) continue;
        if (vzm_checksum(base + m->ents[i].offset, m->ents[i].nbytes) != m->ents[i].fnv64) bad++;
    }
    return bad;
}

/* ------------------------------------------------------------------ expert prefetch */

static void *pf_worker(void *p) {
    vz_llm *m = p;
    for (;;) {
        pthread_mutex_lock(&m->pfmu);
        while (!m->pf_stop && m->pf_jh == m->pf_jt) pthread_cond_wait(&m->pfcv, &m->pfmu);
        if (m->pf_stop && m->pf_jh == m->pf_jt) { pthread_mutex_unlock(&m->pfmu); return NULL; }
        const int s = m->pf_job_slot[m->pf_jh % m->pf_jcap];
        m->pf_jh++;
        const int key = m->eslot_key[s];
        pthread_mutex_unlock(&m->pfmu);
        const size_t ke = (size_t)key;
        const int rerr = read_full(m->fd_direct, m->eslot[s], m->ex_len[ke], (off_t)m->ex_off[ke]);
        pthread_mutex_lock(&m->pfmu);
        m->eslot_loading[s] = 0;
        if (rerr) {                              /* failed prefetch: forget it; the sync path re-reads */
            if (m->eslot_key[s] == key) { m->key_slot[key] = -1; m->eslot_key[s] = -1; }
            m->eslot_pref[s] = 0;
            pthread_cond_broadcast(&m->pfdone);
            pthread_mutex_unlock(&m->pfmu);
            continue;
        }
        ST_LOCK(m);
        m->st[S_BYTES] += (double)m->ex_len[ke]; m->st[S_EXP_BYTES] += (double)m->ex_len[ke];
        m->st[S_PF_BYTES] += (double)m->ex_len[ke];
        m->le_bytes[key / m->E] += (double)m->ex_len[ke]; m->le_reads[key / m->E] += 1;
        ST_UNLOCK(m);
        pthread_cond_broadcast(&m->pfdone);
        pthread_mutex_unlock(&m->pfmu);
    }
}

static void pf_drain(vz_llm *m) {
    if (!m->pf_nth) return;
    pthread_mutex_lock(&m->pfmu);
    for (;;) {
        int busy = m->pf_jh != m->pf_jt;
        for (int c = 0; c < m->n_eslots && !busy; c++) busy |= m->eslot_loading[c];
        if (!busy) break;
        pthread_cond_wait(&m->pfdone, &m->pfmu);
    }
    pthread_mutex_unlock(&m->pfmu);
}

static void pf_stop_threads(vz_llm *m) {
    if (!m->pf_nth) return;
    pf_drain(m);
    pthread_mutex_lock(&m->pfmu);
    m->pf_stop = 1;
    pthread_cond_broadcast(&m->pfcv);
    pthread_mutex_unlock(&m->pfmu);
    for (int i = 0; i < m->pf_nth; i++) pthread_join(m->pf_th[i], NULL);
    m->pf_nth = 0;
}

int vz_llm_set_prefetch(vz_llm *m, int mode, int lookahead, int topn, int threads, const float *table) {
    if (m->mode != VZ_MODE_STREAM || !m->E) return -1;
    pf_stop_threads(m);
    const int L = (int)m->h.n_layers, E = m->E;
    free(m->pf_table); m->pf_table = NULL;
    free(m->pf_pred); free(m->pf_npred); free(m->last_sel); free(m->pf_job_slot);
    m->pf_pred = NULL; m->pf_npred = NULL; m->last_sel = NULL; m->pf_job_slot = NULL;
    m->pf_mode = mode; m->pf_look = lookahead; m->pf_topn = topn;
    if (!mode) return 0;
    if (lookahead < 1 || lookahead >= L || topn < 1 || topn > E) return -2;
    if (mode == 2) {
        if (!table) return -3;
        m->pf_table = malloc(sizeof(float) * L * E * E);
        memcpy(m->pf_table, table, sizeof(float) * L * E * E);
    }
    m->pf_pred = malloc(sizeof(int) * L * topn);
    m->pf_npred = malloc(sizeof(int) * L);
    for (int l = 0; l < L; l++) m->pf_npred[l] = -1;
    m->last_sel = malloc(sizeof(int) * L * m->h.top_k);
    m->pf_jcap = 4 * E;
    m->pf_job_slot = malloc(sizeof(int) * m->pf_jcap);
    m->pf_jh = m->pf_jt = 0;
    m->pf_stop = 0;
    pthread_mutex_init(&m->pfmu, NULL);
    pthread_cond_init(&m->pfcv, NULL);
    pthread_cond_init(&m->pfdone, NULL);
    m->pf_nth = threads < 1 ? 1 : threads > 8 ? 8 : threads;
    for (int i = 0; i < m->pf_nth; i++) pthread_create(&m->pf_th[i], NULL, pf_worker, m);
    return 0;
}

/* after layer l of a single-token step: predict the experts of layer l2 = l + look and start reading the
 * ones not cached into l2's partition. x = residual stream after layer l. */
static void pf_issue(vz_llm *m, int l, const float *x) {
    const vzm_header *h = &m->h;
    const int L = (int)h->n_layers, E = m->E, d = (int)h->d_model, K = (int)h->top_k;
    const int l2 = l + m->pf_look;
    if (l2 >= L) return;                                 /* next token's layers depend on the sampled token */
    float score[256];
    if (m->pf_mode == 1) {                                /* pre-gating: router of l2 on the current stream */
        if (!m->dres_want[l2] || !m->dres[l2]) return;    /* needs l2's router + norm in RAM */
        const uint8_t *b2 = m->dres[l2] - m->lay_off[l2];
        vz_tensor Wn = resolve(m, m->lt[l2][T_FFN_NORM], b2), Wr = resolve(m, m->lt[l2][T_ROUTER], b2);
        float *xn = malloc(sizeof(float) * d);
        vz_rmsnorm(x, (const float *)Wn.w, d, h->rms_eps, xn);
        const float *W = (const float *)Wr.w;
        for (int e = 0; e < E; e++) {
            float sacc = 0.f;
            for (int i = 0; i < d; i++) sacc += W[(size_t)e * d + i] * xn[i];
            score[e] = sacc;
        }
        free(xn);
    } else {                                              /* table: sum over experts chosen at layer l */
        for (int e = 0; e < E; e++) score[e] = 0.f;
        for (int k = 0; k < K; k++) {
            const float *row = m->pf_table + ((size_t)l * E + m->last_sel[l * K + k]) * E;
            for (int e = 0; e < E; e++) score[e] += row[e];
        }
    }
    int pred[256], np = 0;
    for (int k = 0; k < m->pf_topn; k++) {               /* top-n by score */
        int b = -1;
        for (int e = 0; e < E; e++) {
            int taken = 0;
            for (int j = 0; j < np; j++) if (pred[j] == e) { taken = 1; break; }
            if (!taken && (b < 0 || score[e] > score[b])) b = e;
        }
        pred[np++] = b;
    }
    for (int j = 0; j < np; j++) m->pf_pred[l2 * m->pf_topn + j] = pred[j];
    m->pf_npred[l2] = np;
    pthread_mutex_lock(&m->pfmu);
    for (int j = 0; j < np; j++) {
        const int key = l2 * E + pred[j];
        if (m->key_slot[key] >= 0) continue;              /* already cached (or being loaded) */
        int best = -1;
        for (int c = m->pl_lo[l2]; c < m->pl_hi[l2]; c++) {
            if (m->eslot_loading[c]) continue;
            int k2 = m->eslot_key[c], inpred = 0;
            for (int q = 0; q < np && k2 >= 0; q++) if (k2 == l2 * E + pred[q]) { inpred = 1; break; }
            if (inpred) continue;
            if (best < 0 || m->eslot_tick[c] < m->eslot_tick[best]) best = c;
        }
        if (best < 0) break;
        if (m->eslot_key[best] >= 0) m->key_slot[m->eslot_key[best]] = -1;
        if (m->eslot_pref[best]) m->st[S_PF_WASTE] += (double)m->max_ex;
        m->eslot_key[best] = key; m->key_slot[key] = best; m->eslot_tick[best] = ++m->tick;
        m->eslot_loading[best] = 1; m->eslot_pref[best] = 1;
        m->pf_job_slot[m->pf_jt % m->pf_jcap] = best;
        m->pf_jt++;
        m->st[S_PF_ISSUED] += 1;
    }
    pthread_cond_broadcast(&m->pfcv);
    pthread_mutex_unlock(&m->pfmu);
}

/* ------------------------------------------------------------------ LM head modes */

#define HEAD_BLOCK 64                                /* rows per streamed block */

static size_t head_rowb(const vzm_entry *e) {
    const size_t K = e->shape[1];
    return e->dtype == VZ_DT_F32 ? K * 4 : e->dtype == VZ_DT_Q8 ? K : K / 2;
}

/* read rows [r0, r1) of the head (codes + scales + mins) into m->hblk and return a tensor view of them */
static int head_read_rows(vz_llm *m, int r0, int r1, vz_tensor *view) {
    const vzm_entry *e = &m->ents[m->t_head];
    const int K = (int)e->shape[1], M = (int)e->shape[0], G = K / VZ_GROUP, n = r1 - r0;
    const size_t rowb = head_rowb(e);
    const uint64_t nw = (uint64_t)M * rowb, off_s = (nw + 63) & ~63ull, off_m = off_s + (((uint64_t)M * G * 2 + 63) & ~63ull);
    uint64_t want[3][2] = {{e->offset + (uint64_t)r0 * rowb, (uint64_t)n * rowb},
                           {e->offset + off_s + (uint64_t)r0 * G * 2, (uint64_t)n * G * 2},
                           {e->offset + off_m + (uint64_t)r0 * G * 2, (uint64_t)n * G * 2}};
    const int parts = e->dtype == VZ_DT_F32 ? 1 : 3;
    uint8_t *dst = m->hblk, *ptr[3];
    for (int i = 0; i < parts; i++) {
        const uint64_t a = want[i][0] / ALIGN * ALIGN, b = up4k(want[i][0] + want[i][1]);
        if (read_full(m->fd_direct, dst, b - a, (off_t)a)) { snprintf(m->last_err, sizeof m->last_err, "I/O error reading LM head rows"); return -1; }
        ptr[i] = dst + (want[i][0] - a);
        dst += b - a;
        m->head_bytes_read += (double)(b - a);
        ST_LOCK(m); m->st[S_BYTES] += (double)(b - a); ST_UNLOCK(m);
    }
    view->dtype = (int)e->dtype; view->M = n; view->K = K; view->w = ptr[0];
    view->scale = parts == 3 ? (const uint16_t *)ptr[1] : NULL; view->mins = parts == 3 ? (const uint16_t *)ptr[2] : NULL;
    return 0;
}

/* mode 0: resident (default). mode 1: STREAM the whole head every token in blocks (exact, bit-identical,
 * head not resident). mode 2: EXACT TOP-K: hot rows resident; every other row v is computed only if its
 * Cauchy-Schwarz bound sum_g ||W_vg|| * ||x^_g|| can reach the K-th best logit found so far, so the top-K
 * tokens and their logits are exact; rows proven below the K-th best are reported as -inf. */
int vz_llm_set_head_mode(vz_llm *m, int mode, const int *hot_ids, int n_hot, int topk) {
    if (m->mode != VZ_MODE_STREAM || m->h.tie) return -1;      /* tied head doubles as the embedding table */
    const vzm_entry *e = &m->ents[m->t_head];
    const int V = (int)e->shape[0], K = (int)e->shape[1], G = K / VZ_GROUP;
    big_free(m->hot_buf); m->hot_buf = NULL; free(m->hot_ids); m->hot_ids = NULL; free(m->row_gnorm); m->row_gnorm = NULL;
    big_free(m->hblk); m->hblk = NULL;
    m->head_mode = mode; m->head_topk = topk < 1 ? 1 : topk; m->n_hot = 0;
    m->hblk = big_alloc(3 * up4k((size_t)HEAD_BLOCK * head_rowb(e) + 2 * ALIGN) + 8 * ALIGN);
    if (mode == 0) { big_free(m->hblk); m->hblk = NULL; return 0; }
    /* the resident head is released (that is the point); norms + hot rows replace it */
    if (m->gbuf_head) {
        const double sz = (double)up4k(e->offset + e->nbytes) - (double)(e->offset / ALIGN * ALIGN);
        big_free(m->gbuf_head); m->gbuf_head = NULL;
        m->st[S_MEM_GLOBAL] -= sz;
    }
    if (mode == 1) return 0;
    if (G > 64 || n_hot < m->head_topk) return -2;
    m->row_gnorm = malloc(sizeof(float) * (size_t)V * G);
    float *row = malloc(sizeof(float) * K);
    for (int r0 = 0; r0 < V; r0 += HEAD_BLOCK) {               /* one streaming pass: group norms of every row */
        const int r1 = r0 + HEAD_BLOCK < V ? r0 + HEAD_BLOCK : V;
        vz_tensor bv;
        if (head_read_rows(m, r0, r1, &bv)) { free(row); return -3; }
        for (int r = r0; r < r1; r++) {
            vz_dequant_row(&bv, r - r0, row);
            for (int g = 0; g < G; g++) {
                double s2 = 0;
                for (int k = 0; k < VZ_GROUP; k++) s2 += (double)row[g * VZ_GROUP + k] * row[g * VZ_GROUP + k];
                m->row_gnorm[(size_t)r * G + g] = (float)sqrt(s2);
            }
        }
    }
    free(row);
    /* hot rows: gather codes/scales/mins into one resident tensor */
    const size_t rowb = head_rowb(e);
    m->n_hot = n_hot;
    m->hot_ids = malloc(sizeof(int) * n_hot);
    memcpy(m->hot_ids, hot_ids, sizeof(int) * n_hot);
    const size_t nw = (size_t)n_hot * rowb, ss = (size_t)n_hot * G * 2;
    const size_t total = ((nw + 63) & ~(size_t)63) + 2 * ((ss + 63) & ~(size_t)63);
    m->hot_buf = big_alloc(total);
    uint8_t *cw = m->hot_buf, *cs = m->hot_buf + ((nw + 63) & ~(size_t)63), *cm = cs + ((ss + 63) & ~(size_t)63);
    for (int i = 0; i < n_hot; i++) {
        vz_tensor bv;
        if (head_read_rows(m, hot_ids[i], hot_ids[i] + 1, &bv)) return -3;
        memcpy(cw + (size_t)i * rowb, bv.w, rowb);
        if (bv.scale) { memcpy(cs + (size_t)i * G * 2, bv.scale, G * 2); memcpy(cm + (size_t)i * G * 2, bv.mins, G * 2); }
    }
    m->hot.dtype = (int)e->dtype; m->hot.M = n_hot; m->hot.K = K; m->hot.w = cw;
    m->hot.scale = e->dtype == VZ_DT_F32 ? NULL : (const uint16_t *)cs; m->hot.mins = e->dtype == VZ_DT_F32 ? NULL : (const uint16_t *)cm;
    m->st[S_MEM_GLOBAL] += (double)total + (double)V * G * 4;
    m->head_bytes_read = 0;
    return 0;
}

/* logits of one position under the current head mode */
static int head_logits(vz_llm *m, const float *x, float *out) {
    const vzm_entry *e = &m->ents[m->t_head];
    const int V = (int)e->shape[0], K = (int)e->shape[1], G = K / VZ_GROUP;
    m->head_calls += 1;
    if (m->head_mode == 1) {
        for (int r0 = 0; r0 < V; r0 += HEAD_BLOCK * 32) {        /* 2048-row blocks */
            const int r1 = r0 + HEAD_BLOCK * 32 < V ? r0 + HEAD_BLOCK * 32 : V;
            for (int b0 = r0; b0 < r1; b0 += HEAD_BLOCK) {
                const int b1 = b0 + HEAD_BLOCK < r1 ? b0 + HEAD_BLOCK : r1;
                vz_tensor bv;
                if (head_read_rows(m, b0, b1, &bv)) return -1;
                vz_matmul(&bv, x, 1, out + b0);
            }
        }
        m->head_rows_computed += V;
        return 0;
    }
    /* mode 2: exact top-K */
    const int Kt = m->head_topk;
    float *hl = malloc(sizeof(float) * m->n_hot), xg[64];
    vz_matmul(&m->hot, x, 1, hl);
    for (int v = 0; v < V; v++) out[v] = -INFINITY;
    for (int i = 0; i < m->n_hot; i++) out[m->hot_ids[i]] = hl[i];
    /* K-th largest computed logit */
    float *tmp = malloc(sizeof(float) * m->n_hot);
    memcpy(tmp, hl, sizeof(float) * m->n_hot);
    for (int a = 0; a < Kt; a++) {                               /* partial selection */
        int b = a;
        for (int i = a + 1; i < m->n_hot; i++) if (tmp[i] > tmp[b]) b = i;
        float t = tmp[a]; tmp[a] = tmp[b]; tmp[b] = t;
    }
    float tau = tmp[Kt - 1];
    free(tmp); free(hl);
    vz_act_group_norms((int)e->dtype, x, K, xg);
    uint8_t *need = calloc((V + HEAD_BLOCK - 1) / HEAD_BLOCK, 1);
    for (int v = 0; v < V; v++) {
        if (out[v] != -INFINITY) continue;                       /* hot row: already exact */
        const float *n = m->row_gnorm + (size_t)v * G;
        double b = 0;
        for (int g = 0; g < G; g++) b += (double)n[g] * xg[g];
        if (b * (1.0 + 1e-4) + 1e-5 >= tau) need[v / HEAD_BLOCK] = 1;   /* slack covers float rounding */
    }
    float blk[HEAD_BLOCK];
    for (int bi = 0; bi < (V + HEAD_BLOCK - 1) / HEAD_BLOCK; bi++) {
        if (!need[bi]) continue;
        const int b0 = bi * HEAD_BLOCK, b1 = b0 + HEAD_BLOCK < V ? b0 + HEAD_BLOCK : V;
        vz_tensor bv;
        if (head_read_rows(m, b0, b1, &bv)) { free(need); return -1; }
        vz_matmul(&bv, x, 1, blk);
        for (int r = b0; r < b1; r++) out[r] = blk[r - b0];
        m->head_rows_computed += b1 - b0;
    }
    free(need);
    m->head_rows_computed += m->n_hot;
    return 0;
}

void vz_llm_head_stats(const vz_llm *m, double out[3]) {
    out[0] = m->head_calls; out[1] = m->head_rows_computed; out[2] = m->head_bytes_read;
}

/* ------------------------------------------------------------------ KV cache */

static size_t kv_pos_bytes(const vz_llm *m) {      /* one position, K or V, one layer */
    const size_t kvd = (size_t)m->h.n_kv * m->h.head_dim;
    return m->kv_type == VZ_KV_Q8 ? kvd + (size_t)m->h.n_kv * sizeof(float) : kvd * sizeof(float);
}

static size_t kv_page_bytes(const vz_llm *m) { return (size_t)m->kv_page * kv_pos_bytes(m); }

/* store k/v of one position (rope already applied) */
static int kv_store(vz_llm *m, int l, int p, const float *k, const float *v) {
    const int pg = p / m->kv_page, off = p % m->kv_page, nkv = m->h.n_kv, hd = m->h.head_dim, kvd = nkv * hd;
    uint8_t **kp = &m->kpg[(size_t)l * m->kv_npages + pg], **vp = &m->vpg[(size_t)l * m->kv_npages + pg];
    if (!*kp) {
        /* pages inside the reservation are already counted by engine_mem(); beyond it they need room */
        const double after = m->kv_alloc + 2.0 * kv_page_bytes(m);
        const double reserved = 2.0 * m->h.n_layers * (double)(m->kv_reserve > 0 ? m->kv_reserve : m->max_seq) * kv_pos_bytes(m);
        if (after > reserved && mem_check(m, after - (reserved > m->kv_alloc ? reserved : m->kv_alloc), "KV cache page")) return -1;
        *kp = big_alloc(kv_page_bytes(m)); *vp = big_alloc(kv_page_bytes(m));
        if (!*kp || !*vp) { snprintf(m->last_err, sizeof m->last_err, "mmap failed for a KV page"); return -1; }
        m->kv_alloc += 2.0 * kv_page_bytes(m);
        m->st[S_KV] = m->kv_alloc;
    }
    if (m->kv_type == VZ_KV_F32) {
        memcpy(*kp + (size_t)off * kvd * 4, k, sizeof(float) * kvd);
        memcpy(*vp + (size_t)off * kvd * 4, v, sizeof(float) * kvd);
    } else {                                         /* int8 codes [page][kvd] then scales [page][nkv] */
        for (int w = 0; w < 2; w++) {
            const float *src = w ? v : k;
            int8_t *codes = (int8_t *)(w ? *vp : *kp) + (size_t)off * kvd;
            float *scl = (float *)((w ? *vp : *kp) + (size_t)m->kv_page * kvd) + (size_t)off * nkv;
            for (int hh = 0; hh < nkv; hh++) {
                float mx = 0.f;
                for (int i = 0; i < hd; i++) mx = fmaxf(mx, fabsf(src[hh * hd + i]));
                const float sc = mx > 0 ? mx / 127.f : 1.f, inv = 1.f / sc;
                scl[hh] = mx > 0 ? sc : 0.f;
                for (int i = 0; i < hd; i++) codes[hh * hd + i] = (int8_t)lrintf(src[hh * hd + i] * inv);
            }
        }
    }
    return 0;
}

int vz_llm_set_kv(vz_llm *m, int type, int page_positions) {
    if (type != VZ_KV_F32 && type != VZ_KV_Q8) return -1;
    for (int i = 1; i < VZ_MAX_SESSIONS; i++)
        if (m->sess[i].live || m->cur_sess != 0) {
            snprintf(m->last_err, sizeof m->last_err, "refused: set_kv with open KV sessions (free them first)");
            return -2;
        }
    if (page_positions < 1) page_positions = 64;
    const int L = (int)m->h.n_layers;
    for (int i = 0; i < L * m->kv_npages; i++) { big_free(m->kpg[i]); big_free(m->vpg[i]); }
    free(m->kpg); free(m->vpg);
    m->kv_type = type; m->kv_page = page_positions;
    m->kv_npages = (m->max_seq + page_positions - 1) / page_positions;
    m->kpg = calloc((size_t)L * m->kv_npages, sizeof(uint8_t *));
    m->vpg = calloc((size_t)L * m->kv_npages, sizeof(uint8_t *));
    m->kv_alloc = 0; m->st[S_KV] = 0; m->kv_used = 0;
    return 0;
}

/* free KV pages entirely beyond `keep` positions (context reset / reuse of a shorter prefix) */
int vz_llm_kv_release(vz_llm *m, int keep) {
    const int L = (int)m->h.n_layers, first = (keep + m->kv_page - 1) / m->kv_page;
    int freed = 0;
    for (int l = 0; l < L; l++)
        for (int pg = first; pg < m->kv_npages; pg++) {
            const size_t i = (size_t)l * m->kv_npages + pg;
            if (m->kpg[i]) { big_free(m->kpg[i]); big_free(m->vpg[i]); m->kpg[i] = m->vpg[i] = NULL; freed++; }
        }
    m->kv_alloc -= 2.0 * freed * kv_page_bytes(m);
    m->st[S_KV] = m->kv_alloc;
    if (m->kv_used > keep) m->kv_used = keep;
    return freed;
}

/* ---- KV sessions: several independent sequences on one loaded model (weights shared, one KV cache each).
 * Session 0 always exists. Switching parks the active page table and activates another one (pointer swap; the
 * KV contents are never copied or mixed). Inactive sessions' pages count against the engine memory limit. */
int vz_llm_kv_session_new(vz_llm *m) {
    const size_t n = (size_t)m->h.n_layers * m->kv_npages;
    for (int i = 1; i < VZ_MAX_SESSIONS; i++)
        if (!m->sess[i].live && i != m->cur_sess) {
            m->sess[i].kpg = calloc(n, sizeof(uint8_t *));
            m->sess[i].vpg = calloc(n, sizeof(uint8_t *));
            if (!m->sess[i].kpg || !m->sess[i].vpg) {
                free(m->sess[i].kpg); free(m->sess[i].vpg); m->sess[i].kpg = m->sess[i].vpg = NULL;
                return -6;
            }
            m->sess[i].alloc = 0; m->sess[i].used = 0; m->sess[i].live = 1;
            return i;
        }
    snprintf(m->last_err, sizeof m->last_err, "refused: all %d KV sessions in use", VZ_MAX_SESSIONS);
    return -1;
}

static int sess_valid(const vz_llm *m, int id) {
    return id >= 0 && id < VZ_MAX_SESSIONS && (id == 0 || m->sess[id].live || id == m->cur_sess);
}

int vz_llm_kv_session_switch(vz_llm *m, int id) {
    if (!sess_valid(m, id)) return -1;
    if (id == m->cur_sess) return 0;
    const int c = m->cur_sess;
    m->sess[c].kpg = m->kpg; m->sess[c].vpg = m->vpg; m->sess[c].alloc = m->kv_alloc; m->sess[c].used = m->kv_used;
    m->sess[c].live = 1;
    m->kv_alloc_other += m->kv_alloc;
    m->kpg = m->sess[id].kpg; m->vpg = m->sess[id].vpg; m->kv_alloc = m->sess[id].alloc; m->kv_used = m->sess[id].used;
    m->kv_alloc_other -= m->kv_alloc;
    m->sess[id].kpg = m->sess[id].vpg = NULL;
    m->cur_sess = id;
    m->st[S_KV] = m->kv_alloc;
    return 0;
}

int vz_llm_kv_session_current(const vz_llm *m) { return m->cur_sess; }

/* free an inactive session (id != 0, id != current); its pages are released */
int vz_llm_kv_session_free(vz_llm *m, int id) {
    if (id <= 0 || id >= VZ_MAX_SESSIONS || !m->sess[id].live || id == m->cur_sess) return -1;
    const size_t n = (size_t)m->h.n_layers * m->kv_npages;
    for (size_t i = 0; i < n; i++) { big_free(m->sess[id].kpg[i]); big_free(m->sess[id].vpg[i]); }
    free(m->sess[id].kpg); free(m->sess[id].vpg);
    m->kv_alloc_other -= m->sess[id].alloc;
    memset(&m->sess[id], 0, sizeof m->sess[id]);
    return 0;
}

/* positions used by a session (0 if it does not exist) */
int vz_llm_kv_session_used(const vz_llm *m, int id) {
    if (!sess_valid(m, id)) return -1;
    return id == m->cur_sess ? m->kv_used : m->sess[id].used;
}

/* ------------------------------------------------------------------ forward */

/* causal attention of T query rows (positions pos..pos+T-1) of layer l over the paged KV cache (F32 or INT8);
 * shared by vz_llm_forward and vz_llm_attention so both are the same arithmetic */
static void attn_core(vz_llm *m, int l, const float *q, float *att, int T, int pos) {
    const vzm_header *h = &m->h;
    const int nh = h->n_heads, nkv = h->n_kv, hd = h->head_dim, qd = nh * hd, kvd = nkv * hd, grp = nh / nkv;
    uint8_t **kpl = m->kpg + (size_t)l * m->kv_npages, **vpl = m->vpg + (size_t)l * m->kv_npages;
    const int PG = m->kv_page, q8 = m->kv_type == VZ_KV_Q8, nkvh = nkv;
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
                    const int pg = j / PG, of = j % PG;
                    float s = 0.f;
                    if (!q8) {
                        const float *kk = (const float *)kpl[pg] + (size_t)of * kvd + (size_t)kh * hd;
                        for (int i = 0; i < hd; i++) s += qq[i] * kk[i];
                    } else {
                        const int8_t *kk = (const int8_t *)kpl[pg] + (size_t)of * kvd + (size_t)kh * hd;
                        const float ks = ((const float *)(kpl[pg] + (size_t)PG * kvd))[(size_t)of * nkvh + kh];
                        for (int i = 0; i < hd; i++) s += qq[i] * (float)kk[i];
                        s *= ks;
                    }
                    sc[j] = s * scale;
                    if (sc[j] > mx) mx = sc[j];
                }
                double sum = 0;
                for (int j = 0; j <= p; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
                const float inv = (float)(1.0 / sum);
                float *out = att + (size_t)t * qd + (size_t)hh * hd;
                for (int i = 0; i < hd; i++) out[i] = 0.f;
                for (int j = 0; j <= p; j++) {
                    const int pg = j / PG, of = j % PG;
                    const float pj = sc[j] * inv;
                    if (!q8) {
                        const float *vv = (const float *)vpl[pg] + (size_t)of * kvd + (size_t)kh * hd;
                        for (int i = 0; i < hd; i++) out[i] += pj * vv[i];
                    } else {
                        const int8_t *vv = (const int8_t *)vpl[pg] + (size_t)of * kvd + (size_t)kh * hd;
                        const float w = pj * ((const float *)(vpl[pg] + (size_t)PG * kvd))[(size_t)of * nkvh + kh];
                        for (int i = 0; i < hd; i++) out[i] += w * (float)vv[i];
                    }
                }
            }
        free(sc);
    }
}

/* sess == NULL: T consecutive positions pos.. of the current KV session (vz_llm_forward).
 * sess != NULL (S1, vz_llm_forward_batch): row t is ONE token of KV session sess[t] at that session's next position;
 * every matrix multiply runs over all T rows at once (one pass over the weights), while RoPE, the KV write and
 * attention run per row inside its own session (session switch = pointer swap). Per row the arithmetic is the same
 * as a T = 1 forward of that session alone. */
static int forward_impl(vz_llm *m, const int32_t *tok, int T, int pos, const int *sess, float *logits, int all_logits) {
    const vzm_header *h = &m->h;
    const int d = h->d_model, nh = h->n_heads, nkv = h->n_kv, hd = h->head_dim, V = h->vocab;
    const int L = h->n_layers, qd = nh * hd, kvd = nkv * hd;
    const int ff = m->E ? (int)h->exp_ff : (int)h->d_ff;
    if (T <= 0) return -1;
    int bpos[VZ_MAX_SESSIONS];
    const int sess0 = m->cur_sess;
    if (sess) {
        if (T > VZ_MAX_SESSIONS) return -1;
        for (int t = 0; t < T; t++) {
            if (!sess_valid(m, sess[t])) { snprintf(m->last_err, sizeof m->last_err, "batch: no KV session %d", sess[t]); return -1; }
            for (int u = 0; u < t; u++)
                if (sess[u] == sess[t]) { snprintf(m->last_err, sizeof m->last_err, "batch: session %d twice", sess[t]); return -1; }
            bpos[t] = vz_llm_kv_session_used(m, sess[t]);
            if (bpos[t] + 1 > m->max_seq) return -1;
            if (m->kv_reserve > 0 && bpos[t] + 1 > m->kv_reserve) {
                snprintf(m->last_err, sizeof m->last_err, "refused: context %d exceeds the KV reservation of %d positions",
                         bpos[t] + 1, m->kv_reserve);
                m->st[S_REFUSALS] += 1;
                return -5;
            }
        }
        all_logits = 1;
    } else {
        if (pos + T > m->max_seq) return -1;
        if (m->kv_reserve > 0 && pos + T > m->kv_reserve) {
            snprintf(m->last_err, sizeof m->last_err, "refused: context %d exceeds the KV reservation of %d positions",
                     pos + T, m->kv_reserve);
            m->st[S_REFUSALS] += 1;
            return -5;
        }
    }
    for (int t = 0; t < T; t++) if (tok[t] < 0 || tok[t] >= V) { fprintf(stderr, "vz_llm: token %d out of range\n", tok[t]); return -2; }
    double t_start = now();
    float *x = malloc(sizeof(float) * T * d), *xn = malloc(sizeof(float) * T * d);
    float *q = malloc(sizeof(float) * T * qd), *k = malloc(sizeof(float) * T * kvd), *v = malloc(sizeof(float) * T * kvd);
    float *att = malloc(sizeof(float) * T * qd), *o = malloc(sizeof(float) * T * d);
    float *g = malloc(sizeof(float) * (size_t)T * ff), *u = malloc(sizeof(float) * (size_t)T * ff);

    if (m->tr) m->tr_base = m->tr_head;
    int err = 0;
    m->last_err[0] = 0;
    for (int t = 0; t < T; t++) embd_row(m, tok[t], x + (size_t)t * d);
    if (m->io_err) { snprintf(m->last_err, sizeof m->last_err, "I/O error reading embedding rows"); err = -4; }
    dump(m, "embed", -1, x, (int64_t)T * d);

    for (int l = 0; l < L && !err; l++) {
        const uint8_t *base = acquire_layer(m, l);
        if (!base) { err = -4; break; }
        vz_tensor W[T_NLAYER];
        for (int i = 0; i < T_NLAYER; i++) if (m->lt[l][i] >= 0) W[i] = resolve(m, m->lt[l][i], base);

        /* --- attention block --- */
        for (int t = 0; t < T; t++) norm_apply(m, x + (size_t)t * d, m->lt[l][T_ATTN_NORM] >= 0 ? (const float *)W[T_ATTN_NORM].w : NULL, d, xn + (size_t)t * d);
        dump(m, "attn_norm", l, xn, (int64_t)T * d);
        mm(m, &W[T_WQ], xn, T, q);
        mm(m, &W[T_WK], xn, T, k);
        mm(m, &W[T_WV], xn, T, v);
        if (m->lt[l][T_BQ] >= 0) { add_bias(q, &W[T_BQ], T, qd); add_bias(k, &W[T_BK], T, kvd); add_bias(v, &W[T_BV], T, kvd); }
        if (h->clip_qkv > 0.f) {                       /* OLMo: clamp q, k, v */
            const float c = h->clip_qkv;
            for (size_t i = 0; i < (size_t)T * qd; i++) q[i] = q[i] < -c ? -c : q[i] > c ? c : q[i];
            for (size_t i = 0; i < (size_t)T * kvd; i++) { k[i] = k[i] < -c ? -c : k[i] > c ? c : k[i]; v[i] = v[i] < -c ? -c : v[i] > c ? c : v[i]; }
        }
        if (m->lt[l][T_QNORM] >= 0)
            for (int t = 0; t < T; t++) {
                vz_rmsnorm(q + (size_t)t * qd, (const float *)W[T_QNORM].w, qd, h->rms_eps, q + (size_t)t * qd);
                vz_rmsnorm(k + (size_t)t * kvd, (const float *)W[T_KNORM].w, kvd, h->rms_eps, k + (size_t)t * kvd);
            }
        double ta = now();
        if (!sess) {
            for (int t = 0; t < T; t++) {
                vz_rope(q + (size_t)t * qd, nh, hd, pos + t, h->rope_theta);
                vz_rope(k + (size_t)t * kvd, nkv, hd, pos + t, h->rope_theta);
                if (kv_store(m, l, pos + t, k + (size_t)t * kvd, v + (size_t)t * kvd)) { err = -6; break; }
                if (pos + t + 1 > m->kv_used) m->kv_used = pos + t + 1;
            }
            if (err) { release_layer(m, l); break; }
            attn_core(m, l, q, att, T, pos);
        } else {
            for (int t = 0; t < T && !err; t++) {          /* per row, inside its own KV session */
                const int p = bpos[t];
                vz_llm_kv_session_switch(m, sess[t]);
                vz_rope(q + (size_t)t * qd, nh, hd, p, h->rope_theta);
                vz_rope(k + (size_t)t * kvd, nkv, hd, p, h->rope_theta);
                if (kv_store(m, l, p, k + (size_t)t * kvd, v + (size_t)t * kvd)) { err = -6; break; }
                if (p + 1 > m->kv_used) m->kv_used = p + 1;
                attn_core(m, l, q + (size_t)t * qd, att + (size_t)t * qd, 1, p);
            }
            if (err) { release_layer(m, l); break; }
        }
        m->st[S_ATTN] += now() - ta;
        dump(m, "attn_ctx", l, att, (int64_t)T * qd);       /* input of wo (calibration, phase 17) */
        mm(m, &W[T_WO], att, T, o);
        dump(m, "attn_out", l, o, (int64_t)T * d);
        for (size_t i = 0; i < (size_t)T * d; i++) x[i] += o[i];

        /* --- MLP block: dense SwiGLU or sparse MoE --- */
        for (int t = 0; t < T; t++) norm_apply(m, x + (size_t)t * d, m->lt[l][T_FFN_NORM] >= 0 ? (const float *)W[T_FFN_NORM].w : NULL, d, xn + (size_t)t * d);
        dump(m, "ffn_in", l, xn, (int64_t)T * d);            /* input of router / gate / up (calibration) */
        if (m->E) {
            if (moe_block(m, l, base, xn, T, o)) { err = -4; release_layer(m, l); break; }
        } else {
            mm(m, &W[T_GATE], xn, T, g);
            mm(m, &W[T_UP], xn, T, u);
            for (size_t i = 0; i < (size_t)T * ff; i++) { float a = g[i]; g[i] = a / (1.f + expf(-a)) * u[i]; }
            dump(m, "mlp_h", l, g, (int64_t)T * ff);         /* input of w_down (calibration) */
            mm(m, &W[T_DOWN], g, T, o);
        }
        dump(m, "mlp_out", l, o, (int64_t)T * d);
        for (size_t i = 0; i < (size_t)T * d; i++) x[i] += o[i];
        dump(m, "layer_out", l, x, (int64_t)T * d);
        if (m->pf_nth && T == 1 && !sess) pf_issue(m, l, x);
        release_layer(m, l);
    }
    if (sess) vz_llm_kv_session_switch(m, sess0);

    if (err) {                       /* failed step: resynchronise the stream, report, caller may retry */
        free(x); free(xn); free(q); free(k); free(v); free(att); free(o); free(g); free(u);
        if (m->mode == VZ_MODE_STREAM) { io_stop(m); m->io_err = 0; io_start(m); }
        if (!m->last_err[0]) snprintf(m->last_err, sizeof m->last_err, "forward failed");
        return err;
    }
    /* --- final norm + LM head --- */
    const int t_first = all_logits ? 0 : T - 1, nt = T - t_first;
    for (int t = t_first; t < T; t++) norm_apply(m, x + (size_t)t * d, m->t_norm >= 0 ? (const float *)m->norm.w : NULL, d, xn + (size_t)t * d);
    dump(m, "final_norm", -1, xn + (size_t)t_first * d, (int64_t)nt * d);
    if (m->head_mode == 0) {
        mm(m, &m->head, xn + (size_t)t_first * d, nt, logits);
    } else {
        double th = now();
        for (int t = 0; t < nt; t++)
            if (head_logits(m, xn + (size_t)(t_first + t) * d, logits + (size_t)t * V)) { err = -4; break; }
        m->st[S_MATMUL] += now() - th;
        if (err) { free(x); free(xn); free(q); free(k); free(v); free(att); free(o); free(g); free(u); return err; }
    }

    free(x); free(xn); free(q); free(k); free(v); free(att); free(o); free(g); free(u);
    if (m->tr) {
        m->tr_head = (m->tr_head + T) % m->tr_cap;
        m->tr_n = m->tr_n + T > m->tr_cap ? m->tr_cap : m->tr_n + T;
    }
    m->st[S_FWD] += now() - t_start;
    m->st[S_NFWD] += 1;
    m->st[S_NTOK] += T;
    return 0;
}

int vz_llm_forward(vz_llm *m, const int32_t *tok, int T, int pos, float *logits, int all_logits) {
    return forward_impl(m, tok, T, pos, NULL, logits, all_logits);
}

int vz_llm_forward_batch(vz_llm *m, const int32_t *tok, const int *sess, int n, float *logits) {
    if (!sess || n <= 0) return -1;
    return forward_impl(m, tok, n, 0, sess, logits, 1);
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
