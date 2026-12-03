/* VOID ZERO — VOID ISA v0 runtime (phase 9, milestone M1).
 *
 * VOID ISA is a VIRTUAL, hardware-independent instruction set whose operands are whole tensors (registers holding
 * [rows][cols] arrays), not scalar registers: one instruction moves/computes kilobytes to megabytes, so decoding
 * cost is negligible and the same program can later be executed by other backends (FPGA, PIM, custom silicon).
 * This file defines the binary program format (.vzx) and the reference interpreter. Backends in v0:
 *   VZ_BK_CPU : the existing VOID ZERO kernels (vz_matmul, vz_rmsnorm, vz_rope, ...) — the REFERENCE backend
 *   VZ_BK_NDP : VDSP regions marked as SwiGLU experts are sent to the near-data device of phase 8.1
 *               (an EMULATION: a separate process on the same CPU — not physical near-data hardware)
 * Every instruction replicates the arithmetic of vz_llm exactly, so programs compiled from VOID LANG reproduce the
 * existing engine bit for bit (Exact Mode). Specification: docs/09-void-lang-isa-compute-plan.md and docs/09_1.
 *
 * .vzx layout (little endian):
 *   vzx_header
 *   string table   (n_str_bytes: NUL-terminated names)
 *   vzx_reg[n_regs]
 *   vzx_weight[n_weights]
 *   vzx_inst[n_insts]
 */
#ifndef VZ_RT_H
#define VZ_RT_H
#include <stdint.h>
#include "vz_llm.h"

#define VZX_MAGIC 0x3058585AU          /* "ZXX0" */
#define VZX_VERSION 0                  /* version written for programs that only use v0 opcodes */
#define VZX_VERSION_MAX 2              /* v1 = v0 + VPF (phase 10E); v2 = v1 + LATT/MLA/SATT/SROUTE (S4); every older
                                          program runs unchanged */

enum vzx_dtype { VZX_F32 = 0, VZX_I32 = 1 };
enum vzx_rows {                        /* how many rows a register has at run time */
    VZX_ROWS_FIXED = 0,                /* rows_fixed */
    VZX_ROWS_T = 1,                    /* number of tokens of this run */
    VZX_ROWS_TK = 2,                   /* T * k (routing results) */
    VZX_ROWS_N = 3,                    /* rows routed to the current expert inside a VDSP region */
    VZX_ROWS_OUT = 4                   /* T (all positions) or 1 (last position), chosen per run */
};
enum vzx_place { VZX_HOST = 0, VZX_BANK = 1 };

enum vzx_op {
    VOP_END = 0,
    VOP_EMB = 1,    /* a[t] = row ids[t] of weight W           ops: a, b=ids(i32)        imm0=W            */
    VOP_NORM = 2,   /* a[t] = norm(b[t]) (w or none)           ops: a, b                 imm0=W|-1 imm1=kind imm2..3=eps(double) */
    VOP_QMV = 3,    /* a = b W^T  (Q4G64/Q8G64/F32 kernels)    ops: a, b                 imm0=W (bit15: expert-relative) flags: LAST */
    VOP_MAP = 4,    /* elementwise                             ops: a, b, c              imm0=fn            */
    VOP_CLIP = 5,   /* a = clamp(a, -c, c)                     ops: a                    imm0=c (f32 bits)  */
    VOP_ROPE = 6,   /* rotary, position = pos + row            ops: a                    imm0=heads imm1=dim imm2..3=theta(double) */
    VOP_KVW = 7,    /* KV[layer][pos+t] = (b[t], c[t])         ops: b=k, c=v             imm0=layer         */
    VOP_ATT = 8,    /* causal attention over KV                ops: a, b=q               imm0=layer imm1=heads imm2=kv_heads imm3=dim */
    VOP_ROUTE = 9,  /* softmax + top-k (MoE router)            ops: a=ids(i32) b=w c=logits  imm0=k imm1=norm_topk */
    VOP_DSP = 10,   /* dispatch tokens to experts, run region, ordered reduction
                       ops: a=out b=x c=ids d=w e=region_in f=region_out
                       imm0=expert-set weight imm1=region first inst imm2=region length imm3=bit0 swiglu-expert */
    VOP_BIAS = 11,  /* a[t] += W                               ops: a                    imm0=W             */
    /* ---- VZX v1 ---- */
    VOP_PF = 12,    /* prefetch hint: the residual stream after layer imm0 is in register a; the engine may predict
                       and start loading layer imm0+lookahead's experts. A pure hint: never changes any result; no-op
                       when prefetch is off, the model is RAM-resident, T != 1, or the backend has no expert cache.
                       ops: a                    imm0=layer */
    /* ---- VZX v2 (S4): operations of recent model families; CPU reference kernels in vz_ops2.c ---- */
    VOP_LATT = 13,  /* linear attention, state per layer kept across runs (reset at pos 0; runs must be contiguous)
                       ops: a=o[T][H*dv] b=q[T][H*dk] c=k[T][H*dk] d=v[T][H*dv] e=g(log decay)[T][H*dk]|-1 f=beta[T][H]|-1
                       imm0=layer imm1=H imm2=dk|dv<<16 imm3=mode (0 linear, 1 gated delta rule) */
    VOP_MLA = 14,   /* multi-head latent attention: appends (c, kr) to the layer's latent KV cache, then attends
                       (absorbed form) ops: a=out[T][H*dv] b=q[T][H*(dn+dr)] c=c_kv[T][r] d=k_rope[T][dr]|-1
                       imm0=layer imm1=H|dv<<16 imm2=dn|dr<<16 imm3=W_UK|W_UV<<16 (f32 [H*dn][r], [H*dv][r]) */
    VOP_SATT = 15,  /* DSA sparse attention: appends kI to the layer's index-key cache, selects top-k positions by the
                       indexer score, attends over them in the KV written by KVW
                       ops: a=out b=q c=qI[T][HI*dI] d=wI[T][HI] e=kI[T][dI]
                       imm0=layer imm1=nh|nkv<<16 imm2=hd|dI<<16 imm3=topk|HI<<16 */
    VOP_SROUTE = 16,/* sigmoid routing (+ bias correction, group-limited top-k); output feeds DSP like ROUTE
                       ops: a=ids(i32) b=w c=logits  imm0=k imm1=bias weight|-1 imm2=scale(f32 bits)
                       imm3=n_group|topk_group<<8|norm<<16 */
    VOP_N
};
enum vzx_map { VMAP_ADD = 0, VMAP_SILU_MUL = 1, VMAP_COPY = 2, VMAP_MUL = 3, VMAP_SILU = 4 };
enum vzx_norm { VNORM_RMS = 0, VNORM_LAYER_NOAFFINE = 1 };
#define VZX_FLAG_LAST 1                 /* QMV: only the last row of b */
#define VZX_W_EXPERT 0x8000u            /* weight operand relative to the current expert (index into suffix list) */

#pragma pack(push, 1)
typedef struct {
    uint32_t magic, version;
    uint32_t n_regs, n_weights, n_insts, n_str_bytes;
    uint32_t in_reg, out_reg;          /* input token ids (i32 [T]) and output register */
    uint32_t topk;                     /* k used by VZX_ROWS_TK */
    uint32_t reserved[7];
} vzx_header;
typedef struct {
    uint8_t dtype, rows, place, pad;
    uint32_t rows_fixed, cols;
    uint32_t name;                     /* offset into the string table (debug name) */
} vzx_reg;
typedef struct {
    uint32_t kind;                     /* 0 tensor, 1 expert set */
    uint32_t name;                     /* tensor name, or expert prefix format with %d (e.g. "blk.3.exp.%d.") */
    uint32_t n_suffix;                 /* expert set: number of suffixes */
    uint32_t suffix[4];                /* expert set: string offsets ("w_gate", "w_up", "w_down") */
    int32_t layer;                     /* expert set: layer (for the NDP backend) */
} vzx_weight;
typedef struct {
    uint8_t op, flags;
    uint16_t pad;
    uint16_t o[6];
    uint32_t imm[4];
} vzx_inst;
#pragma pack(pop)

enum { VZ_BK_CPU = 0, VZ_BK_NDP = 1, VZ_BK_FPGA = 2 };

typedef struct vz_rt vz_rt;

/* ---- phase 11: execution trace (input of the cycle-aware simulator, tools/void_sim) ----
 * One record per executed instruction, main program and dispatch regions (one per expert invocation). */
typedef struct {
    int32_t seq, pc, op, layer, expert, rows, in_cols, out_cols;  /* expert -1 outside regions; rows = T or N   */
    int32_t w_dtype, w_M, w_K, ctx;                               /* weight (-1 none); ctx = positions attended */
    int64_t w_bytes;                                              /* bytes of the weight tensor touched          */
    int32_t o[6];                                                 /* register operands (0xFFFF none)            */
    int32_t n_assign, flags;                                      /* DSP: rows routed; flags: bit0 region instr */
} vz_trace_rec;
int vz_rt_trace_enable(vz_rt *rt, int capacity);                  /* 0 disables; records beyond capacity dropped */
int vz_rt_trace_read(vz_rt *rt, vz_trace_rec *out, int max);      /* returns the number of records */

/* ---- phase 11: hardware-neutral backend registry ----
 * A backend declares which opcodes it executes itself (capability bit per opcode); anything else falls back to
 * the CPU reference. VZ_BK_FPGA is declared but has no device: vz_rt_set_backend returns -2 with the reason. */
int vz_rt_backend_info(int backend, char *name, int name_len, uint32_t *caps, int *available);

typedef struct vz_rt vz_rt;
/* load a program; weights are bound from `model` (must be open in RAM mode in v0). max_t: largest T per run,
 * max_seq: KV capacity. Returns NULL on error (vz_rt_error(NULL) holds the reason). */
vz_rt *vz_rt_load(const char *path, vz_llm *model, int max_t, int max_seq);
const char *vz_rt_error(const vz_rt *rt);
void vz_rt_close(vz_rt *rt);
/* backend for VDSP: VZ_BK_CPU (default) or VZ_BK_NDP with a vz_ndp* device; par: experts in parallel when T <= 16 */
int vz_rt_set_backend(vz_rt *rt, int backend, void *ndp, int par);   /* FPGA: ndp = vz_fdev* (src/vz_fpga.h) */
/* KV storage for VKVW/VATT: 0 = runtime-owned contiguous F32 (default, the exact reference of VZX v0);
 * 1 = the engine's paged KV cache: F32 (exact, identical results) or INT8 (approximate) as chosen by vz_llm_set_kv,
 * pages allocated on demand under the engine's memory limit and KV reservation, released by vz_llm_kv_release */
int vz_rt_set_kv_mode(vz_rt *rt, int engine_kv);
/* set an input register (f32 or i32 data, `rows` rows) before vz_rt_run, e.g. for kernel-level programs */
int vz_rt_set_input(vz_rt *rt, int reg, const void *data, int rows);
/* run with T tokens at position pos (token ids go to in_reg if tokens != NULL). out_all: VZX_ROWS_OUT = T if 1
 * else 1. out receives the output register. Returns 0 or a negative error. */
int vz_rt_run(vz_rt *rt, const int32_t *tokens, int T, int pos, int out_all, void *out);
/* number of 4-byte elements vz_rt_run writes to `out` for this T / out_all (size the buffer with it) */
int64_t vz_rt_out_size(const vz_rt *rt, int T, int out_all);
/* register read-back (rows of the last run) */
int vz_rt_get(vz_rt *rt, int reg, void *out, int *rows, int *cols);
/* stats[32]: [0] runs, [1] instructions executed, [2 + op] seconds spent in each opcode (op < 12),
 * [16] register bytes allocated, [17] KV bytes allocated, [18] bytes sent to the NDP device, [19] bytes received,
 * [20] total run seconds, [21] VDSP expert invocations, [22] VDSP fallbacks to CPU,
 * [23] streamed layers cycled without use (ring order), [24] seconds waiting for layers (streaming),
 * [25] prefetch hints passed to the engine (VPF) */
void vz_rt_stats(const vz_rt *rt, double out[32]);
/* H1.6: VQMV rows [0] executed on the FPGA device, [1] that fell back to the CPU after a device error (timeout, tile
 * error, device lost), [2] run on the CPU because the matrix is not offloadable (not Q4, or K > 64 * act_groups);
 * a positive timeout_ms also sets the per-command device timeout (default 2000 ms) */
int vz_rt_fpga_stats(const vz_rt *rt, uint64_t out[3], int timeout_ms);
void vz_rt_reset_stats(vz_rt *rt);
#endif
