/* VOID ZERO — coverage-guided fuzzing of the binary loaders with libFuzzer (S8).
 *
 * One executable per target (-DFUZZ_VZX or default VZM). Each input is placed in an in-memory file (memfd) and opened
 * through /proc/self/fd/N exactly as a file on disk would be:
 *   VZM: vz_llm_open (RAM mode) + one forward of 3 tokens if accepted.
 *   VZX: vz_rt_load against a fixed valid tiny model (VZ_FUZZ_MODEL) + one vz_rt_run of 3 tokens if accepted.
 * Built with ASan + UBSan (scripts/fuzz_check.sh): any out-of-bounds access, use-after-free, UB, crash or hang
 * (libFuzzer -timeout) is a defect. Rejection with an error code is the expected outcome for a malformed file.
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/mman.h>
#include "../src/vz_llm.h"
#include "../src/vz_rt.h"

static int memfile(const uint8_t *d, size_t n, char *path, size_t len) {
    int fd = memfd_create("vzfuzz", 0);
    if (fd < 0) return -1;
    size_t off = 0;
    while (off < n) { ssize_t w = write(fd, d + off, n - off); if (w <= 0) { close(fd); return -1; } off += (size_t)w; }
    snprintf(path, len, "/proc/self/fd/%d", fd);
    return fd;
}

static const int32_t TOK[3] = {1, 2, 3};

#ifdef FUZZ_VZX
static vz_llm *model;
int LLVMFuzzerInitialize(int *argc, char ***argv) {
    const char *p = getenv("VZ_FUZZ_MODEL");
    if (!p || !(model = vz_llm_open(p, 0, 16, 1, 2))) { fprintf(stderr, "set VZ_FUZZ_MODEL to a valid tiny VZM\n"); abort(); }
    return 0;
}
int LLVMFuzzerTestOneInput(const uint8_t *d, size_t n) {
    char path[64];
    int fd = memfile(d, n, path, sizeof path);
    if (fd < 0) return 0;
    vz_rt *rt = vz_rt_load(path, model, 8, 16);
    if (rt) {
        float *out = calloc((size_t)vz_llm_header(model)->vocab * 8, sizeof(float));
        vz_llm_kv_release(model, 0);
        int rc = vz_rt_run(rt, TOK, 3, 0, 0, out);
        if (getenv("VZ_FUZZ_TRACE")) fprintf(stderr, "VZX accepted, run rc=%d out[0]=%g\n", rc, out[0]);
        free(out);
        vz_rt_close(rt);
    }
    close(fd);
    return 0;
}
#else
int LLVMFuzzerTestOneInput(const uint8_t *d, size_t n) {
    char path[64];
    int fd = memfile(d, n, path, sizeof path);
    if (fd < 0) return 0;
    vz_llm *m = vz_llm_open(path, 0, 16, 1, 2);
    if (m) {
        float *out = calloc((size_t)vz_llm_header(m)->vocab, sizeof(float));
        int rc = vz_llm_forward(m, TOK, 3, 0, out, 0);
        if (getenv("VZ_FUZZ_TRACE")) fprintf(stderr, "VZM accepted, forward rc=%d out[0]=%g\n", rc, out[0]);
        free(out);
        vz_llm_close(m);
    }
    close(fd);
    return 0;
}
#endif
