/* VOID ZERO — near-data expert execution: protocol shared by the host library and the device process.
 * Phase 8.1 software prototype (EMULATION on the same CPU — not hardware; see docs/08_1 §Prototype).
 *
 * The "device" is a separate process (build/vz_ndp_device) that owns the expert weights of a VZM model,
 * partitioned over U units ("banks"); the host engine never loads them. Per MoE layer the host sends
 * (layer, expert ids, routing, normalised activations) and receives the reduced output. Shared memory
 * (memfd) + process-shared semaphores; bytes crossing the interface are counted on both sides. */
#ifndef VZ_NDP_H
#define VZ_NDP_H
#include <semaphore.h>
#include <stdint.h>

#define VZ_NDP_MAGIC 0x50444E5AU     /* "ZNDP" */
#define VZ_NDP_MAXE 256

typedef struct {
    uint32_t magic, units, max_t, d, top_k;
    volatile int state;              /* 0 loading, 1 ready, -1 load failed */
    char error[256];
    sem_t req, resp;
    /* request */
    int layer, n_exp, T, quit;
    int experts[VZ_NDP_MAXE], counts[VZ_NDP_MAXE];
    /* response */
    int rc;
    /* device-side counters */
    int fault_count;                 /* > 0: the next requests fail (fault injection for tests) */
    double requests, compute_s, bank_bytes, device_rss_mb, load_s, bytes_in, bytes_out;
    double unit_bytes[64], unit_experts[64];
    /* followed by: int tok[max_t*top_k]; float w[max_t*top_k]; float xn[max_t*d]; float out[max_t*d] */
} vz_ndp_shm;

static inline size_t vz_ndp_shm_size(int max_t, int d, int top_k) {
    return ((sizeof(vz_ndp_shm) + 63) & ~(size_t)63) + (size_t)max_t * top_k * 8 + (size_t)max_t * d * 8 + 4096;
}
static inline int *vz_ndp_tok(vz_ndp_shm *s) { return (int *)((uint8_t *)s + ((sizeof(vz_ndp_shm) + 63) & ~(size_t)63)); }
static inline float *vz_ndp_w(vz_ndp_shm *s) { return (float *)(vz_ndp_tok(s) + (size_t)s->max_t * s->top_k); }
static inline float *vz_ndp_xn(vz_ndp_shm *s) { return vz_ndp_w(s) + (size_t)s->max_t * s->top_k; }
static inline float *vz_ndp_out(vz_ndp_shm *s) { return vz_ndp_xn(s) + (size_t)s->max_t * s->d; }

/* host API (libvoidzero) */
typedef struct vz_ndp vz_ndp;
vz_ndp *vz_ndp_open(const char *device_bin, const char *vzm, int units, int max_t, int timeout_ms);
int vz_ndp_expert_fn(void *user, int layer, int n_exp, const int *experts, const int *counts,
                     const int *tok, const float *w, const float *xn, int T, int d, float *out);
/* out[0..15]: requests, failures, host_wait_s, device_compute_s, bytes_to_device, bytes_from_device,
 * bank_bytes, device_rss_mb, device_load_s, units, alive, unit_bytes_min, unit_bytes_max, 0,0,0 */
void vz_ndp_stats(vz_ndp *n, double out[16]);
void vz_ndp_inject_fault(vz_ndp *n, int count);
int vz_ndp_kill_device(vz_ndp *n);  /* test helper: SIGKILL the device process */
const char *vz_ndp_error(vz_ndp *n);
void vz_ndp_close(vz_ndp *n);
#endif
