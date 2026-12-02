/* VOID ZERO — FPGA device layer (H1.6). See vz_fpga.h. The "mock" device is a SOFTWARE MODEL, not hardware. */
#pragma GCC optimize("fp-contract=off")      /* the epilogue must round every multiply and add separately */
#define _GNU_SOURCE
#include "vz_fpga.h"
#include <dirent.h>
#include <float.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static __thread char g_ferr[256];
const char *vz_fdev_last_error(void) { return g_ferr; }

/* ------------------------------------------------------------------ fp32 semantics of rtl/vz_fp32.svh */
static inline float ftz(float v) { return fabsf(v) < FLT_MIN ? copysignf(0.f, v) : v; }
static inline float f32mul(float a, float b) { return ftz(ftz(a) * ftz(b)); }
static inline float f32add(float a, float b) { return ftz(ftz(a) + ftz(b)); }
static inline float h2f(uint16_t h) { return _cvtsh_ss(h); }
static inline uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float bitsf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* activation quantisation: exactly src/vz_qgemm.c quant_act (one row) */
static void quant_row(const float *x, int K, int8_t *xq, float *sx, float *xs) {
    for (int i = 0; i < K / VZ_GROUP; i++) {
        const float *v = x + (size_t)i * VZ_GROUP;
        float mx = 0.f;
        for (int k = 0; k < VZ_GROUP; k++) mx = fmaxf(mx, fabsf(v[k]));
        float s = mx > 0 ? mx / 127.f : 1.f, inv = 1.f / s;
        int isum = 0;
        for (int k = 0; k < VZ_GROUP; k++) {
            int qv = (int)lrintf(v[k] * inv);
            xq[(size_t)i * VZ_GROUP + k] = (int8_t)qv;
            isum += qv;
        }
        sx[i] = mx > 0 ? s : 0.f;
        xs[i] = sx[i] * (float)isum;
    }
}

/* integer dot of one Q4G64 group (byte j: code j low nibble, code j+32 high nibble) with 64 int8 */
static inline int32_t gdot(const uint8_t *c, const int8_t *a) {
    int32_t d = 0;
    for (int j = 0; j < 32; j++) d += (int32_t)(c[j] & 15) * a[j] + (int32_t)(c[j] >> 4) * a[j + 32];
    return d;
}

/* the epilogue of one row: t_g = f32(dot_g) * (s_g * sx_g), q_g = m_g * xs_g, sequential sums, y = acc + off */
static float epi_row(const int32_t *dots, const uint16_t *s, const uint16_t *m, const float *sx, const float *xs, int G) {
    float acc = 0.f, off = 0.f;
    for (int g = 0; g < G; g++) {
        const float t = f32mul((float)dots[g], f32mul(h2f(s[g]), sx[g]));
        const float q = f32mul(h2f(m[g]), xs[g]);
        if (g == 0) { acc = t; off = q; } else { acc = f32add(acc, t); off = f32add(off, q); }
    }
    return f32add(acc, off);
}

int vz_fpga_qmv_ref(const vz_tensor *W, const float *x, float *y) {
    if (!W || W->dtype != VZ_DT_Q4 || W->K % VZ_GROUP) return VZ_FDEV_EUNSUP;
    const int M = W->M, K = W->K, G = K / VZ_GROUP;
    int8_t *xq = malloc(K); float *sx = malloc(4 * G), *xs = malloc(4 * G);
    if (!xq || !sx || !xs) { free(xq); free(sx); free(xs); return VZ_FDEV_EARG; }
    quant_row(x, K, xq, sx, xs);
    #pragma omp parallel for schedule(static) if (M >= 256)
    for (int r = 0; r < M; r++) {
        int32_t dots[64];
        int32_t *dp = G <= 64 ? dots : malloc(4 * (size_t)G);
        for (int g = 0; g < G; g++) dp[g] = gdot(W->w + (size_t)r * K / 2 + (size_t)g * 32, xq + (size_t)g * VZ_GROUP);
        y[r] = epi_row(dp, W->scale + (size_t)r * G, W->mins + (size_t)r * G, sx, xs, G);
        if (dp != dots) free(dp);
    }
    free(xq); free(sx); free(xs);
    return 0;
}

/* ------------------------------------------------------------------ device object */
struct vz_fdev {
    vz_fdev_caps caps;
    vz_fdev_stats st;
    uint32_t bank_aw, out_aw;
    uint8_t  *bank;      /* [lanes][bank_words][32]  Q4 codes */
    uint32_t *wmeta;     /* [lanes][bank_words]      {min f16, scale f16} */
    int8_t   *act;       /* [act_groups][64] */
    float    *ameta;     /* [act_groups][2]          sx, xs */
    uint32_t *res;       /* [lanes][out_words] */
    uint32_t err, cycles;
    int pending, lost;
    uint64_t n_submit, n_wait;
    long fail_submit, hang, lost_at;
    pthread_mutex_t mu;  /* one command queue: a whole vz_fdev_qmv transaction (load..readback) holds the device */
    char errs[256];
};

static int fail(vz_fdev *d, int rc, const char *msg) {
    if (d) snprintf(d->errs, sizeof d->errs, "%s", msg);
    snprintf(g_ferr, sizeof g_ferr, "%s", msg);
    return rc;
}

int vz_fdev_discover(char *names, int len) {
    int n = 0, used = 0;
    if (names && len > 0) names[0] = 0;
    const char *env = getenv("VZ_FPGA_DEV");
    DIR *dd = opendir("/dev");
    if (dd) {
        struct dirent *e;
        while ((e = readdir(dd))) {
            if (strncmp(e->d_name, "vz_fpga", 7)) continue;
            if (names && used < len) used += snprintf(names + used, len - used, "/dev/%s\n", e->d_name);
            n++;
        }
        closedir(dd);
    }
    if (env && *env) {
        FILE *f = fopen(env, "r+");
        if (f) { fclose(f); if (names && used < len) used += snprintf(names + used, len - used, "%s\n", env); n++; }
    }
    return n;
}

static long kv(const char *spec, const char *key, long def) {
    const char *p = strstr(spec, key);
    size_t kl = strlen(key);
    while (p) {
        if ((p == spec || p[-1] == ':' || p[-1] == ',') && p[kl] == '=') return strtol(p + kl + 1, NULL, 10);
        p = strstr(p + 1, key);
    }
    return def;
}

vz_fdev *vz_fdev_open(const char *spec) {
    if (!spec) { fail(NULL, 0, "no device spec"); return NULL; }
    if (strncmp(spec, "mock", 4) || (spec[4] && spec[4] != ':')) {
        fail(NULL, 0, "real FPGA device: no driver in this build and no board on this machine (BLOCKED, B1)");
        return NULL;
    }
    const long lanes = kv(spec, "lanes", 4), baw = kv(spec, "bank_aw", 11), oaw = kv(spec, "out_aw", 10);
    if (lanes < 2 || lanes > 64 || (lanes & (lanes - 1)) || baw < 4 || baw > 20 || oaw < 2 || oaw > 20) {
        fail(NULL, 0, "mock: bad geometry");
        return NULL;
    }
    vz_fdev *d = calloc(1, sizeof *d);
    if (!d) return NULL;
    pthread_mutex_init(&d->mu, NULL);
    d->bank_aw = (uint32_t)baw; d->out_aw = (uint32_t)oaw;
    d->caps = (vz_fdev_caps){ (uint32_t)lanes, 1u << baw, 64, 1u << oaw, 2, 1, "" };
    snprintf(d->caps.name, sizeof d->caps.name, "MOCK vz_axi_tile model (software, not hardware)");
    const size_t bw = (size_t)lanes << baw;
    d->bank = calloc(bw, 32); d->wmeta = calloc(bw, 4);
    d->act = calloc(64, 64); d->ameta = calloc(64 * 2, 4);
    d->res = calloc((size_t)lanes << oaw, 4);
    d->fail_submit = kv(spec, "fail_submit", 0); d->hang = kv(spec, "hang", 0); d->lost_at = kv(spec, "lost", 0);
    if (!d->bank || !d->wmeta || !d->act || !d->ameta || !d->res) { vz_fdev_close(d); return NULL; }
    return d;
}

void vz_fdev_close(vz_fdev *d) {
    if (!d) return;
    pthread_mutex_destroy(&d->mu);
    free(d->bank); free(d->wmeta); free(d->act); free(d->ameta); free(d->res); free(d);
}

const char *vz_fdev_error(const vz_fdev *d) { return d ? d->errs : g_ferr; }
int vz_fdev_caps_get(const vz_fdev *d, vz_fdev_caps *c) { if (!d || !c) return VZ_FDEV_EARG; *c = d->caps; return 0; }
int vz_fdev_stats_get(const vz_fdev *d, vz_fdev_stats *s) { if (!d || !s) return VZ_FDEV_EARG; *s = d->st; return 0; }

int vz_fdev_load(vz_fdev *d, int meta, int sel, uint32_t addr, const void *data, int nbytes) {
    if (!d || !data) return VZ_FDEV_EARG;
    if (d->lost) return fail(d, VZ_FDEV_ELOST, "device lost");
    if (d->pending) { d->err = 6; return fail(d, VZ_FDEV_ETILE, "write while busy (tile error 6)"); }
    const uint32_t L = d->caps.lanes, bw = d->caps.bank_words;
    if (!sel) {
        if (addr >= L * bw) { d->err = 7; return fail(d, VZ_FDEV_ETILE, "bank address out of range (tile error 7)"); }
        if (!meta) { if (nbytes != 32) return VZ_FDEV_EARG; memcpy(d->bank + (size_t)addr * 32, data, 32); }
        else { if (nbytes != 4) return VZ_FDEV_EARG; memcpy(d->wmeta + addr, data, 4); }
    } else {
        if (addr >= d->caps.act_groups) { d->err = 7; return fail(d, VZ_FDEV_ETILE, "activation address out of range (tile error 7)"); }
        if (!meta) { if (nbytes != 64) return VZ_FDEV_EARG; memcpy(d->act + (size_t)addr * 64, data, 64); }
        else { if (nbytes != 8) return VZ_FDEV_EARG; memcpy(d->ameta + (size_t)addr * 2, data, 8); }
    }
    d->st.loads++; d->st.load_bytes += (uint64_t)nbytes;
    return 0;
}

int vz_fdev_submit(vz_fdev *d, uint32_t wbase, uint32_t rows, uint32_t groups) {
    if (!d) return VZ_FDEV_EARG;
    if (d->lost) return fail(d, VZ_FDEV_ELOST, "device lost");
    if (d->pending) return fail(d, VZ_FDEV_EARG, "submit while a command is pending");
    d->n_submit++; d->st.submits++;
    if (d->lost_at && (long)d->n_submit == d->lost_at) { d->lost = 1; d->st.lost++; return fail(d, VZ_FDEV_ELOST, "device lost (injected)"); }
    const uint32_t L = d->caps.lanes, rb = (rows + L - 1) / L;
    uint32_t e = 0;
    if (rows == 0 || groups == 0) e = 2;
    else if (groups > d->caps.act_groups) e = 3;
    else if ((uint64_t)wbase + (uint64_t)rb * groups > d->caps.bank_words) e = 4;
    else if (rb > d->caps.out_words) e = 5;
    if (!e && d->fail_submit && (long)d->n_submit == d->fail_submit) e = 4;      /* injected */
    if (e) { d->err = e; d->st.tile_errors++; return fail(d, VZ_FDEV_ETILE, "command rejected by the tile"); }
    #pragma omp parallel for schedule(static) if (rows >= 256)
    for (uint32_t r = 0; r < rows; r++) {
        const uint32_t lane = r % L, b = r / L;
        int32_t dots[64];
        uint16_t s[64], m[64];
        float sx[64], xs[64];
        for (uint32_t g = 0; g < groups; g++) {
            const size_t word = ((size_t)lane << d->bank_aw) + wbase + (size_t)b * groups + g;
            dots[g] = gdot(d->bank + word * 32, d->act + (size_t)g * 64);
            s[g] = (uint16_t)(d->wmeta[word] & 0xFFFF); m[g] = (uint16_t)(d->wmeta[word] >> 16);
            sx[g] = d->ameta[2 * g]; xs[g] = d->ameta[2 * g + 1];
        }
        d->res[((size_t)lane << d->out_aw) + b] = fbits(epi_row(dots, s, m, sx, xs, (int)groups));
    }
    d->cycles = ((rb + 2) / 3) * 3 * groups + 12;    /* EPI = 2 issue model, measured in HDL simulation */
    d->st.device_cycles += d->cycles;
    d->pending = 1;
    return 0;
}

int vz_fdev_wait(vz_fdev *d, int timeout_ms, uint32_t *tile_err, uint32_t *cycles) {
    if (!d) return VZ_FDEV_EARG;
    if (d->lost) return fail(d, VZ_FDEV_ELOST, "device lost");
    if (!d->pending) return fail(d, VZ_FDEV_EARG, "wait without a command");
    d->n_wait++;
    if (d->hang && (long)d->n_wait == d->hang) {                 /* injected hang: the done interrupt never comes */
        struct timespec ts = { timeout_ms / 1000, (long)(timeout_ms % 1000) * 1000000L };
        nanosleep(&ts, NULL);
        d->pending = 0; d->st.timeouts++;
        return fail(d, VZ_FDEV_ETIMEOUT, "timeout waiting for the done interrupt (injected)");
    }
    d->pending = 0;
    if (tile_err) *tile_err = d->err;
    if (cycles) *cycles = d->cycles;
    return d->err ? VZ_FDEV_ETILE : 0;
}

int vz_fdev_readback(vz_fdev *d, uint32_t addr, uint32_t count, uint32_t *out) {
    if (!d || !out) return VZ_FDEV_EARG;
    if (d->lost) return fail(d, VZ_FDEV_ELOST, "device lost");
    if (d->pending) return fail(d, VZ_FDEV_EARG, "readback while busy");
    const uint64_t n = (uint64_t)d->caps.lanes << d->out_aw;
    for (uint32_t i = 0; i < count; i++) out[i] = (uint64_t)addr + i < n ? d->res[addr + i] : 0;   /* like the RTL */
    d->st.readback_words += count;
    return 0;
}

static void clear_err(vz_fdev *d) { d->err = 0; }

int vz_fdev_qmv(vz_fdev *d, const vz_tensor *W, const float *x, float *y, int timeout_ms) {
    if (!d || !W || !x || !y) return VZ_FDEV_EARG;
    if (W->dtype != VZ_DT_Q4 || W->K % VZ_GROUP || W->K / VZ_GROUP > (int)d->caps.act_groups)
        return fail(d, VZ_FDEV_EUNSUP, "only Q4G64 with K <= 64 * act_groups is offloaded");
    const int M = W->M, K = W->K, G = K / VZ_GROUP;
    const uint32_t L = d->caps.lanes;
    uint32_t rbmax = d->caps.bank_words / (uint32_t)G;
    if (rbmax > d->caps.out_words) rbmax = d->caps.out_words;
    if (rbmax == 0) return fail(d, VZ_FDEV_EUNSUP, "matrix row does not fit a bank");
    int8_t *xq = malloc(K); float *sx = malloc(4 * G), *xs = malloc(4 * G);
    float *tmp = malloc(sizeof(float) * M);
    uint32_t *rb = malloc(4 * (size_t)rbmax);
    int rc = 0;
    if (!xq || !sx || !xs || !tmp || !rb) { rc = VZ_FDEV_EARG; goto out; }
    pthread_mutex_lock(&d->mu);          /* the runtime may call from several threads (expert regions) */
    d->st.qmv_calls++;
    clear_err(d);
    quant_row(x, K, xq, sx, xs);
    for (int g = 0; g < G && !rc; g++) {
        float am[2] = { sx[g], xs[g] };
        rc = vz_fdev_load(d, 0, 1, (uint32_t)g, xq + (size_t)g * 64, 64);
        if (!rc) rc = vz_fdev_load(d, 1, 1, (uint32_t)g, am, 8);
    }
    for (int r0 = 0; r0 < M && !rc; r0 += (int)(L * rbmax)) {
        const int n = M - r0 < (int)(L * rbmax) ? M - r0 : (int)(L * rbmax);
        for (int j = 0; j < n && !rc; j++) {
            const int r = r0 + j;
            const uint32_t lane = (uint32_t)j % L, b = (uint32_t)j / L;
            for (int g = 0; g < G && !rc; g++) {
                const uint32_t addr = (lane << d->bank_aw) | (b * (uint32_t)G + (uint32_t)g);
                const uint32_t meta = (uint32_t)W->scale[(size_t)r * G + g] | ((uint32_t)W->mins[(size_t)r * G + g] << 16);
                rc = vz_fdev_load(d, 0, 0, addr, W->w + (size_t)r * K / 2 + (size_t)g * 32, 32);
                if (!rc) rc = vz_fdev_load(d, 1, 0, addr, &meta, 4);
            }
        }
        if (!rc) rc = vz_fdev_submit(d, 0, (uint32_t)n, (uint32_t)G);
        uint32_t te = 0, cyc = 0;
        if (!rc) rc = vz_fdev_wait(d, timeout_ms, &te, &cyc);
        const uint32_t words = ((uint32_t)n + L - 1) / L;
        for (uint32_t lane = 0; lane < L && !rc; lane++) {
            rc = vz_fdev_readback(d, lane << d->out_aw, words, rb);
            for (uint32_t b = 0; b < words && !rc; b++) {
                const uint32_t j = b * L + lane;
                if ((int)j < n) tmp[r0 + j] = bitsf(rb[b]);
            }
        }
        d->st.qmv_chunks++;
    }
    if (rc) clear_err(d);
    pthread_mutex_unlock(&d->mu);
    if (!rc) memcpy(y, tmp, sizeof(float) * M);
out:
    free(xq); free(sx); free(xs); free(tmp); free(rb);
    return rc;
}
