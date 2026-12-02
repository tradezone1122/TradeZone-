/* VOID ZERO — FPGA device layer for the VZ_BK_FPGA runtime backend (H1.6).
 *
 * The device interface mirrors the register / stream contract of the board wrapper rtl/vz_axi_tile.sv:
 *   load (one tile memory write: weights, activations, epilogue metadata) -> submit (QMV wbase/rows/groups) ->
 *   wait (done / tile error / timeout / device lost) -> readback (result words).
 * Two implementations:
 *   * "mock"  — an in-process SOFTWARE MODEL of the tile (memories, command checks, error codes, bit-exact fp32
 *               epilogue, cycle count from the HDL-simulation formula). It is NOT hardware and is labelled MOCK in
 *               every report (vz_fdev_caps.is_mock = 1). Fault injection: device error, hang (timeout), disconnect.
 *   * real    — a board driver (PCIe DMA + the wrapper registers). NOT IMPLEMENTED: no FPGA board / driver exists
 *               here (docs/FINAL_BLOCKERS.md B1). vz_fdev_discover() probes for one and finds none on this machine.
 * Results follow the VOID epilogue order (tools/vz_hdl.py epilogue_ref): bit-exact vs vz_fpga_qmv_ref, and within
 * float rounding (not bit-identical) of the CPU kernel, whose AVX-512 summation order differs.
 */
#ifndef VZ_FPGA_H
#define VZ_FPGA_H
#include <stdint.h>
#include "vz_llm.h"

typedef struct vz_fdev vz_fdev;

typedef struct {
    uint32_t lanes, bank_words, act_groups, out_words, epi;  /* tile geometry (per lane: bank / result words) */
    uint32_t is_mock;                                        /* 1: software model, NOT hardware */
    char name[64];
} vz_fdev_caps;

typedef struct {
    uint64_t loads, load_bytes, submits, readback_words, device_cycles;
    uint64_t qmv_calls, qmv_chunks, timeouts, tile_errors, lost;
} vz_fdev_stats;

/* return codes */
enum { VZ_FDEV_OK = 0, VZ_FDEV_EARG = -1, VZ_FDEV_ENODEV = -2, VZ_FDEV_ETIMEOUT = -3, VZ_FDEV_ELOST = -4,
       VZ_FDEV_ETILE = -5, VZ_FDEV_EUNSUP = -6 };

/* Real-device discovery (driver nodes /dev/vz_fpga*, or VZ_FPGA_DEV). Writes names separated by '\n'; returns the
 * number found (0 on this machine). The mock is never listed: it must be opened explicitly. */
int vz_fdev_discover(char *names, int len);

/* spec: "mock[:key=value,...]"  keys: lanes, bank_aw, out_aw (geometry, default 4 / 11 / 10 = rtl defaults),
 *       fail_submit=N (the N-th submit, 1-based, reports tile error 4), hang=N (the N-th wait times out),
 *       lost=N (the device disappears at the N-th submit and stays lost).
 * Any other spec is a real device path: returns NULL (no driver) with the reason in vz_fdev_last_error(). */
vz_fdev *vz_fdev_open(const char *spec);
void vz_fdev_close(vz_fdev *d);
const char *vz_fdev_last_error(void);
const char *vz_fdev_error(const vz_fdev *d);
int vz_fdev_caps_get(const vz_fdev *d, vz_fdev_caps *c);
int vz_fdev_stats_get(const vz_fdev *d, vz_fdev_stats *s);

/* register-level operations (one call = what the DMA / AXI-Lite would do) */
int vz_fdev_load(vz_fdev *d, int meta, int sel, uint32_t addr, const void *data, int nbytes);
int vz_fdev_submit(vz_fdev *d, uint32_t wbase, uint32_t rows, uint32_t groups);
int vz_fdev_wait(vz_fdev *d, int timeout_ms, uint32_t *tile_err, uint32_t *cycles);
int vz_fdev_readback(vz_fdev *d, uint32_t addr, uint32_t count, uint32_t *out);

/* Thread safety: vz_fdev_qmv serialises whole transactions on a device mutex (one tile = one command queue); the
 * register-level calls above are NOT locked and are meant for a single caller (tests, a driver's own queue). */

/* y[M] = W (Q4G64) x[K] on the device: activations quantised exactly like the CPU kernel, rows split into chunks that
 * fit the tile. On any error y is not written and the error code is returned (the runtime then falls back). */
int vz_fdev_qmv(vz_fdev *d, const vz_tensor *W, const float *x, float *y, int timeout_ms);

/* bit-exact C model of the tile epilogue (rtl/vz_epi_pipe.sv == tools/vz_hdl.py epilogue_ref), for checking */
int vz_fpga_qmv_ref(const vz_tensor *W, const float *x, float *y);

#endif
