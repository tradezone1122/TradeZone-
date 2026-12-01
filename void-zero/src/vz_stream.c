/* VOID ZERO — storage-streamed execution prototype (VOID STORAGE + DATAFLOW engines, v0).
 *
 * The model file is NEVER loaded into RAM. Layers are pulled from storage into a small ring
 * of aligned buffers (O_DIRECT, bypassing the page cache) by I/O threads, while compute
 * consumes them in order ("weights flow past the compute, once per sweep"). A sweep processes
 * B token-vectors per weight read, which is the lever that converts storage bandwidth into
 * useful work (B = batch of requests, or k draft tokens verified in one pass).
 *
 *   vz_stream gen  <file> <d> <layers>                 write a synthetic 4-bit model
 *   vz_stream run  <file> [opts]                        sweep it
 *       -B <batch>  -m direct|mmap  -t <io threads>  -r <ring slots>
 *       -k mac4n|lut  -p <passes>  -c <chunk MiB>
 *   vz_stream bw   <file> [-t threads] [-c chunk MiB]   raw O_DIRECT read bandwidth
 *
 * The model is SYNTHETIC (random 4-bit weights, d x d square layers, y = W x,
 * x' = tanh(y / rms(y))). It exercises the same data movement and arithmetic as the weight
 * GEMV/GEMM of a real transformer layer; it is not a language model and produces no text.
 */
#define _GNU_SOURCE
#include "vz_kernels.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <omp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define ALIGN 4096
#define HDR 4096
#define MAGIC 0x4D305A56u /* "VZ0M" */

typedef struct { uint32_t magic, d, nb, layers; uint64_t stride, scale_bytes; } vz_hdr;

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static size_t pad(size_t n) { return (n + ALIGN - 1) / ALIGN * ALIGN; }
static void die(const char *m) { perror(m); exit(1); }

/* ------------------------------------------------------------------ gen */

static int cmd_gen(const char *path, int d, int L) {
    if (d % 128) { fprintf(stderr, "d must be a multiple of 128\n"); return 1; }
    vz_hdr h = {MAGIC, (uint32_t)d, 4, (uint32_t)L, 0, pad(sizeof(float) * d)};
    h.stride = h.scale_bytes + (size_t)d * d / 2;
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) die("open");
    char hb[HDR] = {0};
    memcpy(hb, &h, sizeof h);
    if (pwrite(fd, hb, HDR, 0) != HDR) die("pwrite hdr");
    uint8_t *buf;
    if (posix_memalign((void **)&buf, ALIGN, h.stride)) die("alloc");
    double t0 = now();
    for (int l = 0; l < L; l++) {
        float *sc = (float *)buf;
        for (int r = 0; r < d; r++) sc[r] = 1.0f / sqrtf((float)d) * (0.75f + 0.5f * ((r * 2654435761u + l) % 1000) / 1000.f);
        uint64_t *w = (uint64_t *)(buf + h.scale_bytes);
        size_t nw = (size_t)d * d / 16;
        #pragma omp parallel
        {
            uint64_t s = 0x9E3779B97F4A7C15ull ^ ((uint64_t)l << 32) ^ (uint64_t)omp_get_thread_num() * 0xD1B54A32D192ED03ull;
            #pragma omp for schedule(static)
            for (size_t i = 0; i < nw; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; w[i] = s; }
        }
        size_t off = HDR + (size_t)l * h.stride, done = 0;
        while (done < h.stride) {
            ssize_t n = pwrite(fd, buf + done, h.stride - done, off + done);
            if (n <= 0) die("pwrite");
            done += n;
        }
        if ((l + 1) % 64 == 0 || l + 1 == L)
            fprintf(stderr, "\r  layer %d/%d  %.1f GB  %.1f s", l + 1, L, (HDR + (l + 1.0) * h.stride) / 1e9, now() - t0);
    }
    fsync(fd);
    close(fd);
    fprintf(stderr, "\n");
    printf("model: d=%d layers=%d bits=4 layer_bytes=%llu file_bytes=%llu params=%.3fB\n", d, L,
           (unsigned long long)h.stride, (unsigned long long)(HDR + (size_t)L * h.stride), (double)d * d * L / 1e9);
    free(buf);
    return 0;
}

/* --------------------------------------------------------------- common */

static int open_model(const char *path, int flags, vz_hdr *h) {
    int fd = open(path, flags);
    if (fd < 0) die("open model");
    char hb[HDR] __attribute__((aligned(ALIGN)));
    if (pread(fd, hb, HDR, 0) != HDR) die("read hdr");
    memcpy(h, hb, sizeof *h);
    if (h->magic != MAGIC) { fprintf(stderr, "bad magic\n"); exit(1); }
    return fd;
}

static void read_full(int fd, uint8_t *dst, size_t len, off_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, dst + done, len - done, off + done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) die("pread");
        done += n;
    }
}

/* --------------------------------------------------------------- raw bw */

typedef struct { int fd; size_t from, to, chunk; uint8_t *buf; } bw_arg;
static void *bw_worker(void *p) {
    bw_arg *a = p;
    for (size_t o = a->from; o < a->to; o += a->chunk) {
        size_t n = a->to - o < a->chunk ? a->to - o : a->chunk;
        read_full(a->fd, a->buf, pad(n), o);
    }
    return NULL;
}

static int cmd_bw(const char *path, int nt, size_t chunk) {
    vz_hdr h;
    int fd = open_model(path, O_RDONLY | O_DIRECT, &h);
    size_t total = (size_t)h.layers * h.stride, per = total / nt / chunk * chunk;
    pthread_t th[64]; bw_arg a[64];
    double t0 = now();
    for (int i = 0; i < nt; i++) {
        a[i] = (bw_arg){fd, HDR + i * per, HDR + (i + 1) * per, chunk, NULL};
        if (posix_memalign((void **)&a[i].buf, ALIGN, chunk)) die("alloc");
        pthread_create(&th[i], NULL, bw_worker, &a[i]);
    }
    for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    double dt = now() - t0;
    printf("raw O_DIRECT read: threads=%d chunk=%zuMiB bytes=%.2fGB time=%.2fs -> %.2f GB/s\n", nt,
           chunk >> 20, per * (double)nt / 1e9, dt, per * (double)nt / dt / 1e9);
    for (int i = 0; i < nt; i++) free(a[i].buf);
    close(fd);
    return 0;
}

/* ------------------------------------------------------------- run */

typedef struct {
    int fd, L, R, nio;
    size_t stride, chunk;
    uint8_t **slot;
    long *ready;         /* ready[s] = layer id fully loaded in slot s, or -1 */
    int *stripes;        /* stripes finished for the layer being loaded in slot s */
    long consumed;       /* layers fully consumed by compute (monotonic over all passes) */
    long total_layers;   /* L * passes */
    pthread_mutex_t mu;
    pthread_cond_t cv;
} ring_t;

typedef struct { ring_t *r; int id; } io_arg;

static void *io_worker(void *p) {
    io_arg *a = p;
    ring_t *r = a->r;
    size_t per = pad((r->stride + r->nio - 1) / r->nio);
    size_t from = (size_t)a->id * per, to = from + per < r->stride ? from + per : r->stride;
    for (long g = 0; g < r->total_layers; g++) {
        int s = (int)(g % r->R);
        long layer = g % r->L;
        pthread_mutex_lock(&r->mu);
        while (g - r->R >= r->consumed) pthread_cond_wait(&r->cv, &r->mu);
        pthread_mutex_unlock(&r->mu);
        for (size_t o = from; o < to; o += r->chunk) {
            size_t n = to - o < r->chunk ? to - o : r->chunk;
            read_full(r->fd, r->slot[s] + o, n, HDR + (off_t)layer * r->stride + o);
        }
        pthread_mutex_lock(&r->mu);
        if (++r->stripes[s] == r->nio) { r->stripes[s] = 0; r->ready[s] = g; pthread_cond_broadcast(&r->cv); }
        pthread_mutex_unlock(&r->mu);
    }
    return NULL;
}

static void layer_compute(const uint8_t *layer, const vz_hdr *h, const char *kern, float *X, float *Y, int B) {
    const int d = h->d;
    const float *scale = (const float *)layer;
    const uint8_t *w = layer + h->scale_bytes;
    if (!strcmp(kern, "lut")) vz_lut_gemm_raw(w, scale, d, d, 4, X, Y, B);
    else vz_mac4n_gemm(w, scale, d, d, X, Y, B);
    #pragma omp parallel for
    for (int j = 0; j < B; j++) {
        float *y = Y + (size_t)j * d, *x = X + (size_t)j * d;
        double ss = 0;
        for (int i = 0; i < d; i++) ss += (double)y[i] * y[i];
        float inv = (float)(1.0 / sqrt(ss / d + 1e-12));
        for (int i = 0; i < d; i++) x[i] = tanhf(y[i] * inv);
    }
}

static long max_rss_mb(void) {
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
    return u.ru_maxrss / 1024;
}

static int cmd_run(const char *path, int B, const char *mode, int nio, int R, const char *kern,
                   int passes, size_t chunk) {
    vz_hdr h;
    const int direct = !strcmp(mode, "direct");
    int fd = open_model(path, O_RDONLY | (direct ? O_DIRECT : 0), &h);
    const int d = h.d, L = h.layers;
    float *X = malloc(sizeof(float) * (size_t)d * B), *Y = malloc(sizeof(float) * (size_t)d * B);
    uint64_t s = 42;
    for (size_t i = 0; i < (size_t)d * B; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; X[i] = ((s >> 40) / 16777216.0f) * 2 - 1; }
    const double model_gb = (double)L * h.stride / 1e9;
    printf("# run mode=%s kernel=%s B=%d d=%d layers=%d model=%.2fGB io_threads=%d ring=%d chunk=%zuMiB omp=%d\n",
           mode, kern, B, d, L, model_gb, nio, R, chunk >> 20, omp_get_max_threads());

    ring_t r = {0};
    pthread_t th[64]; io_arg ia[64];
    uint8_t *map = NULL;
    if (direct) {
        r = (ring_t){fd, L, R, nio, h.stride, chunk, NULL, NULL, NULL, 0, (long)L * passes,
                     PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER};
        r.slot = malloc(sizeof(uint8_t *) * R);
        r.ready = malloc(sizeof(long) * R);
        r.stripes = calloc(R, sizeof(int));
        for (int i = 0; i < R; i++) {
            if (posix_memalign((void **)&r.slot[i], ALIGN, h.stride)) die("alloc slot");
            memset(r.slot[i], 0, h.stride);
            r.ready[i] = -1;
        }
        for (int i = 0; i < nio; i++) { ia[i] = (io_arg){&r, i}; pthread_create(&th[i], NULL, io_worker, &ia[i]); }
    } else {
        map = mmap(NULL, HDR + (size_t)L * h.stride, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED) die("mmap");
        madvise(map, HDR + (size_t)L * h.stride, MADV_SEQUENTIAL);
    }

    for (int p = 0; p < passes; p++) {
        double t0 = now(), t_wait = 0, t_comp = 0;
        for (int l = 0; l < L; l++) {
            const long g = (long)p * L + l;
            const uint8_t *layer;
            double tw = now();
            if (direct) {
                const int si = (int)(g % R);
                pthread_mutex_lock(&r.mu);
                while (r.ready[si] != g) pthread_cond_wait(&r.cv, &r.mu);
                pthread_mutex_unlock(&r.mu);
                layer = r.slot[si];
            } else {
                layer = map + HDR + (size_t)l * h.stride;
            }
            double tc = now();
            t_wait += tc - tw;
            layer_compute(layer, &h, kern, X, Y, B);
            t_comp += now() - tc;
            if (direct) {
                pthread_mutex_lock(&r.mu);
                r.consumed = g + 1;
                pthread_cond_broadcast(&r.cv);
                pthread_mutex_unlock(&r.mu);
            }
        }
        double dt = now() - t0;
        double chk = 0;
        for (size_t i = 0; i < (size_t)d * B; i++) chk += X[i] * (double)((i % 7) + 1);
        printf("pass=%d time=%.3fs storage_read=%.2fGB/s tokens/s=%.4f s/token=%.3f io_stall=%.1f%% "
               "compute=%.3fs (%.1f Gweight-op/s) checksum=%.6f\n",
               p, dt, model_gb / dt, B / dt, dt / B, 100 * t_wait / dt, t_comp,
               (double)d * d * L * B / t_comp / 1e9, chk);
        fflush(stdout);
    }
    if (direct) for (int i = 0; i < nio; i++) pthread_join(th[i], NULL);
    printf("max_rss=%ldMB (model file %.2fGB, i.e. RAM/model = %.3f)\n", max_rss_mb(), model_gb,
           max_rss_mb() / 1e3 / model_gb);
    close(fd);
    return 0;
}

int main(int argc, char **argv) {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx512vnni") || !__builtin_cpu_supports("avx512vbmi")) {
        fprintf(stderr, "CPU lacks AVX-512 VNNI/VBMI\n");
        return 2;
    }
    if (argc >= 5 && !strcmp(argv[1], "gen")) return cmd_gen(argv[2], atoi(argv[3]), atoi(argv[4]));
    if (argc >= 3 && (!strcmp(argv[1], "run") || !strcmp(argv[1], "bw"))) {
        int B = 1, nio = 4, R = 4, passes = 1;
        size_t chunk = 4 << 20;
        const char *mode = "direct", *kern = "mac4n";
        for (int i = 3; i + 1 < argc; i += 2) {
            if (!strcmp(argv[i], "-B")) B = atoi(argv[i + 1]);
            else if (!strcmp(argv[i], "-m")) mode = argv[i + 1];
            else if (!strcmp(argv[i], "-t")) nio = atoi(argv[i + 1]);
            else if (!strcmp(argv[i], "-r")) R = atoi(argv[i + 1]);
            else if (!strcmp(argv[i], "-k")) kern = argv[i + 1];
            else if (!strcmp(argv[i], "-p")) passes = atoi(argv[i + 1]);
            else if (!strcmp(argv[i], "-c")) chunk = (size_t)atoi(argv[i + 1]) << 20;
        }
        if (!strcmp(argv[1], "bw")) return cmd_bw(argv[2], nio, chunk);
        return cmd_run(argv[2], B, mode, nio, R, kern, passes, chunk);
    }
    fprintf(stderr, "usage: see header of src/vz_stream.c\n");
    return 1;
}
