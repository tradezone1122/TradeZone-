/* VOID ZERO — kernel & memory benchmarks (real measurements, no synthetic timing).
 *
 *   vz_bench kernels [M] [K] [iters]   : FP32 vs MAC(VNNI) vs LUT on identical low-bit weights
 *   vz_bench membw  [MiB]              : DRAM streaming read bandwidth
 */
#include "vz_kernels.h"
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint64_t xr(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static float gauss(void) {
    double u = ((xr() >> 11) + 1.0) / 9007199254740993.0, v = (xr() >> 11) / 9007199254740992.0;
    return (float)(sqrt(-2 * log(u)) * cos(6.283185307179586 * v));
}

static int cpu_ok(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi");
}

static double rel_err(const float *y, const double *ref, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; i++) { num += (y[i] - ref[i]) * (y[i] - ref[i]); den += ref[i] * ref[i]; }
    return sqrt(num / (den + 1e-300));
}

typedef void (*gemm_fn)(void *, const float *, float *, int);

static double time_it(void (*f)(void *ctx, const float *, float *, int), void *ctx,
                      const float *X, float *Y, int B, int iters) {
    f(ctx, X, Y, B); /* warm-up */
    double best = 1e30;
    for (int rep = 0; rep < 3; rep++) {
        double t0 = now();
        for (int i = 0; i < iters; i++) f(ctx, X, Y, B);
        double dt = (now() - t0) / iters;
        if (dt < best) best = dt;
    }
    return best;
}

typedef struct { const float *W; int M, K; } f32ctx;
static void run_f32(void *c, const float *X, float *Y, int B) {
    f32ctx *k = c; vz_f32_gemm(k->W, k->M, k->K, X, Y, B);
}
static void run_mac(void *c, const float *X, float *Y, int B) { vz_mac_gemm(c, X, Y, B); }
static void run_lut(void *c, const float *X, float *Y, int B) { vz_lut_gemm(c, X, Y, B); }
typedef struct { const uint8_t *w; const float *s; int M, K; } n4ctx;
static void run_mac4n(void *c, const float *X, float *Y, int B) {
    n4ctx *k = c; vz_mac4n_gemm(k->w, k->s, k->M, k->K, X, Y, B);
}

static int bench_kernels(int M, int K, int iters) {
    printf("# kernels M=%d K=%d threads=%d (best of 3 x %d iters)\n", M, K, omp_get_max_threads(), iters);
    printf("%-4s %-3s %-5s %10s %12s %12s %10s\n", "bits", "B", "kern", "time_us", "Gweight-op/s", "eff_GB/s", "rel_err");
    const int Bs[] = {1, 4, 16};
    float *X = malloc(sizeof(float) * K * 16), *Y = malloc(sizeof(float) * M * 16);
    for (int i = 0; i < K * 16; i++) X[i] = gauss();
    uint8_t *q = malloc((size_t)M * K);
    float *scale = malloc(sizeof(float) * M), *W = malloc(sizeof(float) * (size_t)M * K);
    double *ref = malloc(sizeof(double) * M * 16);
    for (int nb = 1; nb <= 4; nb++) {
        const float c0 = ((1 << nb) - 1) * 0.5f;
        for (size_t i = 0; i < (size_t)M * K; i++) q[i] = xr() & ((1 << nb) - 1);
        for (int r = 0; r < M; r++) scale[r] = (0.5f + (xr() % 1000) / 1000.f) / sqrtf((float)K);
        for (size_t i = 0; i < (size_t)M * K; i++) W[i] = (q[i] - c0) * scale[i / K];
        vz_matrix A;
        vz_matrix_init(&A, M, K, nb, q, scale);
        f32ctx fc = {W, M, K};
        uint8_t *n4 = malloc((size_t)M * K / 2);
        if (nb == 4) vz_mac4n_pack(q, M, K, n4);
        n4ctx nc = {n4, scale, M, K};
        for (int bi = 0; bi < 3; bi++) {
            int B = Bs[bi];
            for (int j = 0; j < B; j++)
                for (int r = 0; r < M; r++) {
                    double s = 0;
                    for (int k = 0; k < K; k++) s += (double)W[(size_t)r * K + k] * X[(size_t)j * K + k];
                    ref[(size_t)j * M + r] = s;
                }
            struct { const char *name; void (*f)(void *, const float *, float *, int); void *ctx; double bytes; } ks[] = {
                {"f32", run_f32, &fc, 4.0 * M * K},
                {"mac", run_mac, &A, (double)vz_weight_bytes(M, K, nb)},
                {"lut", run_lut, &A, (double)vz_weight_bytes(M, K, nb)},
                {"mac4n", run_mac4n, &nc, (double)vz_weight_bytes(M, K, nb)},
            };
            for (int i = 0; i < 4; i++) {
                if (i == 0 && nb > 1) continue; /* f32 timing is independent of nb */
                if (i == 3 && nb != 4) continue;
                double t = time_it(ks[i].f, ks[i].ctx, X, Y, B, iters);
                double e = rel_err(Y, ref, (size_t)M * B);
                printf("%-4d %-3d %-5s %10.1f %12.2f %12.2f %10.2e\n", nb, B, ks[i].name, t * 1e6,
                       (double)M * K * B / t * 1e-9, ks[i].bytes / t * 1e-9, e);
            }
        }
        vz_matrix_free(&A);
        free(n4);
    }
    free(X); free(Y); free(q); free(scale); free(W); free(ref);
    return 0;
}

static int bench_membw(size_t mib) {
    size_t n = mib * 1024 * 1024 / 8;
    uint64_t *a = malloc(n * 8);
    #pragma omp parallel for
    for (size_t i = 0; i < n; i++) a[i] = i;
    double best = 1e30; uint64_t sink = 0;
    for (int rep = 0; rep < 5; rep++) {
        double t0 = now();
        uint64_t s = 0;
        #pragma omp parallel for reduction(+:s)
        for (size_t i = 0; i < n; i++) s += a[i];
        double dt = now() - t0;
        sink += s;
        if (dt < best) best = dt;
    }
    printf("membw: %zu MiB read, best %.3f s -> %.2f GB/s (threads=%d, sink=%llu)\n", mib, best,
           n * 8 / best * 1e-9, omp_get_max_threads(), (unsigned long long)(sink & 1));
    free(a);
    return 0;
}

int main(int argc, char **argv) {
    if (!cpu_ok()) { fprintf(stderr, "CPU lacks AVX-512 F/BW/VNNI/VBMI\n"); return 2; }
    if (argc >= 2 && !strcmp(argv[1], "kernels"))
        return bench_kernels(argc > 2 ? atoi(argv[2]) : 4096, argc > 3 ? atoi(argv[3]) : 4096,
                             argc > 4 ? atoi(argv[4]) : 20);
    if (argc >= 2 && !strcmp(argv[1], "membw")) return bench_membw(argc > 2 ? atol(argv[2]) : 4096);
    fprintf(stderr, "usage: %s kernels [M K iters] | membw [MiB]\n", argv[0]);
    return 1;
}
