/* VOID ZERO — near-data expert execution, host side (phase 8.1 prototype, emulated device). See vz_ndp.h. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "vz_llm.h"
#include "vz_ndp.h"

struct vz_ndp {
    vz_ndp_shm *s;
    size_t size;
    pid_t pid;
    int timeout_ms, alive;
    double requests, failures, wait_s, to_dev, from_dev;
    char err[320];
};

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

static int wait_sem(sem_t *s, int ms) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += ms / 1000; ts.tv_nsec += (long)(ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
    while (sem_timedwait(s, &ts) != 0) { if (errno != EINTR) return -1; }
    return 0;
}

vz_ndp *vz_ndp_open(const char *device_bin, const char *vzm, int units, int max_t, int timeout_ms) {
    vz_ndp *n = calloc(1, sizeof *n);
    /* read d / top_k from the model header without loading anything */
    vz_llm *m = vz_llm_open_ex(vzm, VZ_MODE_STREAM, 8, 1, 2, 1);
    if (!m) { free(n); return NULL; }
    const vzm_header *h = vz_llm_header(m);
    const int d = (int)h->d_model, K = (int)h->top_k;
    vz_llm_close(m);
    n->size = vz_ndp_shm_size(max_t, d, K);
    int fd = memfd_create("vz_ndp", 0);
    if (fd < 0 || ftruncate(fd, (off_t)n->size)) { free(n); return NULL; }
    n->s = mmap(NULL, n->size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (n->s == MAP_FAILED) { close(fd); free(n); return NULL; }
    memset(n->s, 0, sizeof *n->s);
    n->s->magic = VZ_NDP_MAGIC; n->s->units = (uint32_t)units; n->s->max_t = (uint32_t)max_t;
    n->s->d = (uint32_t)d; n->s->top_k = (uint32_t)K;
    sem_init(&n->s->req, 1, 0); sem_init(&n->s->resp, 1, 0);
    n->timeout_ms = timeout_ms > 0 ? timeout_ms : 30000;
    n->pid = fork();
    if (n->pid == 0) {                                  /* exec: no OpenMP/thread state is inherited */
        char fds[16], sz[32];
        snprintf(fds, sizeof fds, "%d", fd); snprintf(sz, sizeof sz, "%zu", n->size);
        execl(device_bin, device_bin, fds, sz, vzm, (char *)NULL);
        _exit(127);
    }
    close(fd);
    if (n->pid < 0) { munmap(n->s, n->size); free(n); return NULL; }
    /* wait for the device to load its banks (it posts resp once ready or failed) */
    if (wait_sem(&n->s->resp, 600000) || n->s->state != 1) {
        snprintf(n->err, sizeof n->err, "device failed to start: %s", n->s->state == -1 ? n->s->error : "timeout/exit");
        kill(n->pid, SIGKILL); waitpid(n->pid, NULL, 0); n->pid = 0;
        return n;                                       /* alive = 0: every call falls back */
    }
    n->alive = 1;
    return n;
}

int vz_ndp_expert_fn(void *user, int layer, int n_exp, const int *experts, const int *counts,
                     const int *tok, const float *w, const float *xn, int T, int d, float *out) {
    vz_ndp *n = user;
    n->requests++;
    if (!n->alive || T > (int)n->s->max_t || n_exp > VZ_NDP_MAXE || d != (int)n->s->d) { n->failures++; return -1; }
    vz_ndp_shm *s = n->s;
    int na = 0;
    for (int i = 0; i < n_exp; i++) na += counts[i];
    s->layer = layer; s->n_exp = n_exp; s->T = T;
    memcpy(s->experts, experts, sizeof(int) * n_exp); memcpy(s->counts, counts, sizeof(int) * n_exp);
    memcpy(vz_ndp_tok(s), tok, sizeof(int) * na); memcpy(vz_ndp_w(s), w, sizeof(float) * na);
    memcpy(vz_ndp_xn(s), xn, sizeof(float) * (size_t)T * d);
    n->to_dev += 16.0 + 8.0 * n_exp + 8.0 * na + 4.0 * T * d;
    const double t0 = now();
    sem_post(&s->req);
    if (wait_sem(&s->resp, n->timeout_ms)) {           /* device hung or died: stop using it */
        snprintf(n->err, sizeof n->err, "device did not answer layer %d within %d ms", layer, n->timeout_ms);
        n->alive = 0; n->failures++;
        kill(n->pid, SIGKILL); waitpid(n->pid, NULL, 0); n->pid = 0;
        return -1;
    }
    n->wait_s += now() - t0;
    if (s->rc) { n->failures++; snprintf(n->err, sizeof n->err, "device error %d at layer %d", s->rc, layer); return s->rc; }
    memcpy(out, vz_ndp_out(s), sizeof(float) * (size_t)T * d);
    n->from_dev += 4.0 * T * d;
    return 0;
}

void vz_ndp_stats(vz_ndp *n, double o[16]) {
    memset(o, 0, sizeof(double) * 16);
    o[0] = n->requests; o[1] = n->failures; o[2] = n->wait_s; o[4] = n->to_dev; o[5] = n->from_dev;
    o[9] = n->s ? n->s->units : 0; o[10] = n->alive;
    if (n->s) {
        o[3] = n->s->compute_s; o[6] = n->s->bank_bytes; o[7] = n->s->device_rss_mb; o[8] = n->s->load_s;
        double lo = 1e30, hi = 0;
        for (uint32_t u = 0; u < n->s->units && u < 64; u++) {
            if (n->s->unit_bytes[u] < lo) lo = n->s->unit_bytes[u];
            if (n->s->unit_bytes[u] > hi) hi = n->s->unit_bytes[u];
        }
        o[11] = lo; o[12] = hi;
    }
}

void vz_ndp_inject_fault(vz_ndp *n, int count) { if (n->s) n->s->fault_count = count; }
int vz_ndp_kill_device(vz_ndp *n) { return n->pid > 0 ? kill(n->pid, SIGKILL) : -1; }
const char *vz_ndp_error(vz_ndp *n) { return n->err; }

void vz_ndp_close(vz_ndp *n) {
    if (!n) return;
    if (n->pid > 0) {
        n->s->quit = 1; sem_post(&n->s->req);
        for (int i = 0; i < 200; i++) { if (waitpid(n->pid, NULL, WNOHANG) == n->pid) { n->pid = 0; break; } usleep(10000); }
        if (n->pid > 0) { kill(n->pid, SIGKILL); waitpid(n->pid, NULL, 0); }
    }
    if (n->s) munmap(n->s, n->size);
    free(n);
}
