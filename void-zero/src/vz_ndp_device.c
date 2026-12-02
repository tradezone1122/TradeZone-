/* VOID ZERO — near-data expert execution, DEVICE process (phase 8.1 prototype, emulated on the host CPU).
 *
 *   build/vz_ndp_device <memfd> <shm_size> <model.vzm>      (started by vz_ndp_open, not by hand)
 *
 * Owns all expert weights of the model, partitioned over U units: expert (l, e) lives in the bank of unit
 * (l * E + e) % U, read once from the file and checksum-verified. Per request it computes, for each listed
 * expert and each of its assignments, y = W_down (silu(W_gate x) * (W_up x)) with the engine's own kernels
 * (vz_matmul, same tensors as the host's local path) — units in parallel — then reduces
 * out[tok] += w * y in the host's order, so the result is bit-identical to local execution. */
#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <omp.h>
#include "vz_llm.h"
#include "vz_ndp.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

static double rss_mb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256]; double v = 0;
    while (f && fgets(line, sizeof line, f)) if (!strncmp(line, "VmRSS:", 6)) { v = atof(line + 6) / 1024; break; }
    if (f) fclose(f);
    return v;
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const int fd = atoi(argv[1]);
    const size_t size = strtoull(argv[2], NULL, 10);
    vz_ndp_shm *s = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (s == MAP_FAILED || s->magic != VZ_NDP_MAGIC) return 3;
    const double t_load = now();
    vz_llm *m = vz_llm_open_ex(argv[3], VZ_MODE_STREAM, 8, 1, 2, 1);   /* header + tables only */
    if (!m) { snprintf(s->error, sizeof s->error, "cannot open %s", argv[3]); s->state = -1; sem_post(&s->resp); return 4; }
    const vzm_header *h = vz_llm_header(m);
    const int L = (int)h->n_layers, E = (int)h->n_experts, d = (int)h->d_model, ff = (int)h->exp_ff;
    const int U = (int)s->units;
    if (!E || U < 1 || U > 64) { snprintf(s->error, sizeof s->error, "not a MoE model or bad unit count"); s->state = -1; sem_post(&s->resp); return 5; }
    /* bank layout: each unit gets one allocation holding its experts back to back */
    size_t *bank_size = calloc(U, sizeof(size_t));
    uint64_t *eoff = malloc(sizeof(uint64_t) * L * E), *elen = malloc(sizeof(uint64_t) * L * E);
    size_t *epos = malloc(sizeof(size_t) * L * E);
    for (int l = 0; l < L; l++)
        for (int e = 0; e < E; e++) {
            const int k = l * E + e, u = k % U;
            vz_llm_expert_extent(m, l, e, &eoff[k], &elen[k]);
            epos[k] = bank_size[u]; bank_size[u] += elen[k];
        }
    uint8_t **bank = calloc(U, sizeof(uint8_t *));
    vz_tensor *tens = malloc(sizeof(vz_tensor) * 3 * L * E);
    FILE *fp = fopen(argv[3], "rb");
    int bad = 0;
    for (int u = 0; u < U && !bad; u++) {
        bank[u] = mmap(NULL, bank_size[u], PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (bank[u] == MAP_FAILED) { bad = 1; break; }
        s->unit_bytes[u] = (double)bank_size[u];
    }
    for (int k = 0; k < L * E && !bad; k++) {
        uint8_t *dst = bank[k % U] + epos[k];
        if (fseeko(fp, (off_t)eoff[k], SEEK_SET) || fread(dst, 1, elen[k], fp) != elen[k]) { bad = 2; break; }
        if (vz_llm_expert_tensors(m, k / E, k % E, dst, 1, &tens[3 * k])) { bad = 3; break; }
        s->unit_experts[k % U] += 1;
    }
    if (fp) fclose(fp);
    if (bad) {
        snprintf(s->error, sizeof s->error, bad == 3 ? "expert checksum mismatch" : "cannot load the expert banks");
        s->state = -1; sem_post(&s->resp); return 6;
    }
    for (int u = 0; u < U; u++) s->bank_bytes += (double)bank_size[u];
    s->device_rss_mb = rss_mb(); s->load_s = now() - t_load;
    const int maxT = (int)s->max_t, K = (int)s->top_k;
    float *ybuf = malloc(sizeof(float) * (size_t)maxT * K * d);            /* y of every assignment */
    float *gbuf = malloc(sizeof(float) * (size_t)maxT * K * ff), *ubuf = malloc(sizeof(float) * (size_t)maxT * K * ff);
    float *xbuf = malloc(sizeof(float) * (size_t)maxT * K * d);
    s->state = 1;
    sem_post(&s->resp);
    for (;;) {
        while (sem_wait(&s->req) != 0) {}
        if (s->quit) break;
        const double t0 = now();
        if (s->fault_count > 0) { s->fault_count--; s->rc = -7; sem_post(&s->resp); continue; }
        const int l = s->layer, ne = s->n_exp, T = s->T;
        const int *tok = vz_ndp_tok(s);
        const float *w = vz_ndp_w(s), *xn = vz_ndp_xn(s);
        int start[VZ_NDP_MAXE + 1];
        start[0] = 0;
        for (int i = 0; i < ne; i++) start[i + 1] = start[i] + s->counts[i];
        int rc = 0;
        /* the units work in parallel; each expert is computed by the unit that owns it */
        #pragma omp parallel for schedule(dynamic, 1) num_threads(U < 4 ? U : 4)
        for (int i = 0; i < ne; i++) {
            const int e = s->experts[i], k = l * E + e, n = start[i + 1] - start[i];
            if (e < 0 || e >= E || l < 0 || l >= L) { rc = -8; continue; }
            float *X = xbuf + (size_t)start[i] * d, *g = gbuf + (size_t)start[i] * ff, *uu = ubuf + (size_t)start[i] * ff;
            for (int j = 0; j < n; j++) memcpy(X + (size_t)j * d, xn + (size_t)tok[start[i] + j] * d, sizeof(float) * d);
            vz_matmul(&tens[3 * k], X, n, g);
            vz_matmul(&tens[3 * k + 1], X, n, uu);
            for (size_t q = 0; q < (size_t)n * ff; q++) { float a = g[q]; g[q] = a / (1.f + expf(-a)) * uu[q]; }
            vz_matmul(&tens[3 * k + 2], g, n, ybuf + (size_t)start[i] * d);
        }
        /* output reduction, in the host's order (expert by expert, assignment by assignment) */
        float *out = vz_ndp_out(s);
        memset(out, 0, sizeof(float) * (size_t)T * d);
        for (int j = 0; j < start[ne]; j++)
            for (int q = 0; q < d; q++) out[(size_t)tok[j] * d + q] += w[j] * ybuf[(size_t)j * d + q];
        s->bytes_in += 16.0 + 8.0 * ne + 8.0 * start[ne] + 4.0 * T * d;
        s->bytes_out += 4.0 * T * d;
        s->requests += 1; s->compute_s += now() - t0;
        s->rc = rc;
        sem_post(&s->resp);
    }
    vz_llm_close(m);
    return 0;
}
