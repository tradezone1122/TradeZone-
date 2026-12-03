/* VOID ZERO — compute vs data-movement microbenchmark (phase 8.1, step 5/6).
 *
 * Times the engine's real kernel (vz_matmul_blob from libvoidzero.so: Q4G64 / Q8G64 / F32, AVX-512 VNNI)
 * on OLMoE-shaped matrices in two regimes that separate COMPUTE from DATA MOVEMENT:
 *   hot  : the same matrix every call (pool = 1 matrix, stays in L2/LLC) -> compute-limited time
 *   cold : cycle through a pool of distinct matrices much larger than the LLC -> weights stream from DRAM
 * and for batch sizes T (tokens sharing one weight read: weight reuse). It also measures the plain DRAM
 * read bandwidth of the same pool with the same threads (no compute) — the memory roof.
 *
 *   build/vz_compute_bench <dtype 0=f32 1=q8 2=q4> <M> <K> <T> <pool_MB> <seconds>
 *   build/vz_compute_bench membw <pool_MB> <seconds>
 *   build/vz_compute_bench conc <dtype> <M> <K> <T> <pool_MB> <seconds> <n>
 *       S2: n threads at once, each calling the kernel single-threaded on its own part of the cold pool (as the
 *       runtime's expert-parallel dispatch: one expert per thread, nested parallel regions serialised); prints the
 *       per-call time of one thread under that contention.
 * Prints one JSON object. Values in the matrices are random (timing does not depend on them; correctness of
 * the kernels is covered by tests/test_ops.py and the model-level bit-exact tests).
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>
#include "vz_llm.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static size_t pad64(size_t n) { return (n + 63) & ~(size_t)63; }

static size_t blob_bytes(int dt, int M, int K) {
    size_t G = (size_t)M * (K / 64);
    if (dt == 0) return (size_t)M * K * 4;
    size_t codes = dt == 2 ? (size_t)M * K / 2 : (size_t)M * K;
    return pad64(codes) + 2 * pad64(G * 2);
}

static void fill(uint8_t *b, int dt, int M, int K, uint64_t *s) {
    size_t n = blob_bytes(dt, M, K);
    for (size_t i = 0; i < n; i += 8) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; memcpy(b + i, s, n - i < 8 ? n - i : 8); }
    if (dt == 0) { float *f = (float *)b; for (size_t i = 0; i < (size_t)M * K; i++) f[i] = (float)((int)(i % 7) - 3) * 0.01f; return; }
    size_t codes = dt == 2 ? (size_t)M * K / 2 : (size_t)M * K, G = (size_t)M * (K / 64);
    uint16_t *sc = (uint16_t *)(b + pad64(codes)), *mn = (uint16_t *)(b + pad64(codes) + pad64(G * 2));
    for (size_t g = 0; g < G; g++) { sc[g] = 0x1C00; mn[g] = 0x9C00; }   /* fp16 0.0039, -0.0039 */
}

int main(int argc, char **argv) {
    if (argc >= 4 && !strcmp(argv[1], "membw")) {
        size_t n = (size_t)atoi(argv[2]) << 20; double secs = atof(argv[3]);
        uint64_t *p = aligned_alloc(64, n); memset(p, 1, n);
        double t0 = now(), bytes = 0; uint64_t sink = 0; int it = 0;
        while (now() - t0 < secs || it < 2) {
            uint64_t s = 0;
            #pragma omp parallel for reduction(+:s) schedule(static)
            for (size_t i = 0; i < n / 8; i += 8) s += p[i] + p[i+1] + p[i+2] + p[i+3] + p[i+4] + p[i+5] + p[i+6] + p[i+7];
            sink += s; bytes += n; it++;
        }
        double dt = now() - t0;
        printf("{\"mode\":\"membw\",\"pool_bytes\":%zu,\"threads\":%d,\"seconds\":%.4f,\"GBps\":%.3f,\"sink\":%llu}\n",
               n, omp_get_max_threads(), dt, bytes / dt / 1e9, (unsigned long long)(sink & 1));
        return 0;
    }
    if (argc >= 9 && !strcmp(argv[1], "conc")) {
        int dt = atoi(argv[2]), M = atoi(argv[3]), K = atoi(argv[4]), T = atoi(argv[5]), n = atoi(argv[8]);
        size_t pool = (size_t)atof(argv[6]) << 20; double secs = atof(argv[7]);
        size_t bb = pad64(blob_bytes(dt, M, K));
        int P = pool <= bb ? 1 : (int)(pool / bb);
        if (n < 1 || P < n) { fprintf(stderr, "pool too small for %d threads\n", n); return 2; }
        uint8_t *blobs = aligned_alloc(64, (size_t)P * bb);
        uint64_t seed = 0x9E3779B97F4A7C15ULL;
        for (int i = 0; i < P; i++) fill(blobs + (size_t)i * bb, dt, M, K, &seed);
        long calls[256] = {0}; double el[256] = {0}; float y0 = 0;
        #pragma omp parallel num_threads(n)
        {
            const int id = omp_get_thread_num(), per = P / n;
            float *X = aligned_alloc(64, pad64(sizeof(float) * T * K)), *Y = aligned_alloc(64, pad64(sizeof(float) * T * M));
            for (int i = 0; i < T * K; i++) X[i] = (float)(((i + id) * 2654435761u) % 2001) / 1000.0f - 1.0f;
            for (int i = 0; i < per; i++) vz_matmul_blob(dt, blobs + (size_t)(id * per + i) * bb, M, K, X, T, Y);
            #pragma omp barrier
            long c = 0; double t0 = now();
            while (now() - t0 < secs || c < 8) { vz_matmul_blob(dt, blobs + (size_t)(id * per + c % per) * bb, M, K, X, T, Y); c++; }
            el[id] = now() - t0; calls[id] = c;
            if (id == 0) y0 = Y[0];
            free(X); free(Y);
        }
        double us = 0, tc = 0;
        for (int i = 0; i < n; i++) { us += el[i] / calls[i] * 1e6; tc += calls[i]; }
        us /= n;
        printf("{\"mode\":\"conc\",\"dtype\":\"%s\",\"M\":%d,\"K\":%d,\"T\":%d,\"pool_matrices\":%d,\"pool_bytes\":%zu,"
               "\"threads_concurrent\":%d,\"calls\":%.0f,\"us_per_call_per_thread\":%.3f,\"aggregate_weight_GBps\":%.3f,\"y0\":%g}\n",
               dt == 0 ? "f32" : dt == 1 ? "q8g64" : "q4g64", M, K, T, P, (size_t)P * bb, n, tc, us,
               n * blob_bytes(dt, M, K) / (us * 1e-6) / 1e9, y0);
        return 0;
    }
    if (argc < 7) { fprintf(stderr, "usage: %s dtype M K T pool_MB seconds | membw pool_MB seconds\n", argv[0]); return 2; }
    int dt = atoi(argv[1]), M = atoi(argv[2]), K = atoi(argv[3]), T = atoi(argv[4]);
    size_t pool = (size_t)atof(argv[5]) << 20; double secs = atof(argv[6]);
    size_t bb = pad64(blob_bytes(dt, M, K));
    int P = pool <= bb ? 1 : (int)(pool / bb);
    uint8_t *blobs = aligned_alloc(64, (size_t)P * bb);
    uint64_t seed = 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < P; i++) fill(blobs + (size_t)i * bb, dt, M, K, &seed);
    float *X = aligned_alloc(64, pad64(sizeof(float) * T * K)), *Y = aligned_alloc(64, pad64(sizeof(float) * T * M));
    for (int i = 0; i < T * K; i++) X[i] = (float)((i * 2654435761u) % 2001) / 1000.0f - 1.0f;
    for (int i = 0; i < P && i < 4; i++) vz_matmul_blob(dt, blobs + (size_t)i * bb, M, K, X, T, Y);   /* warm-up */
    if (P > 1) for (int i = 0; i < P; i++) vz_matmul_blob(dt, blobs + (size_t)i * bb, M, K, X, T, Y); /* touch all */
    long calls = 0; double t0 = now();
    while (now() - t0 < secs || calls < 8) {
        vz_matmul_blob(dt, blobs + (size_t)(calls % P) * bb, M, K, X, T, Y);
        calls++;
    }
    double el = now() - t0, macs = (double)calls * M * K * T;
    printf("{\"mode\":\"%s\",\"dtype\":\"%s\",\"M\":%d,\"K\":%d,\"T\":%d,\"pool_matrices\":%d,\"pool_bytes\":%zu,"
           "\"weight_bytes_per_call\":%zu,\"threads\":%d,\"calls\":%ld,\"seconds\":%.4f,\"us_per_call\":%.3f,"
           "\"us_per_token\":%.3f,\"GMACs\":%.3f,\"weight_GBps\":%.3f,\"MAC_per_weight_byte\":%.3f,\"y0\":%g}\n",
           P == 1 ? "hot" : "cold", dt == 0 ? "f32" : dt == 1 ? "q8g64" : "q4g64", M, K, T, P, (size_t)P * bb,
           blob_bytes(dt, M, K), omp_get_max_threads(), calls, el, el / calls * 1e6, el / calls / T * 1e6,
           macs / el / 1e9, (double)calls * blob_bytes(dt, M, K) / el / 1e9, (double)M * K * T / blob_bytes(dt, M, K), Y[0]);
    return 0;
}
