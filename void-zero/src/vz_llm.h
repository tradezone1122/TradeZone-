/*
 * VOID ZERO — language-model runtime (VOID NEURAL + AI EXECUTION engines, v1).
 *
 * Executes a decoder-only transformer stored in a VZM v1 file (see tools/vz_import.py).
 * Every arithmetic operation of the model (embedding, RMSNorm, RoPE, GQA attention with KV cache,
 * SwiGLU MLP, residuals, LM head, sampling) is implemented here in C. No external inference
 * library is used. Tokenisation is done by the caller (see tools/vz_lib.py).
 *
 * Supported architectures: arch 1 = Qwen2 (dense, q/k/v bias), arch 2 = OLMoE (sparse MoE, q/k RMSNorm).
 *
 * Two weight residency modes:
 *   VZ_MODE_RAM    : the whole file is read into RAM once.
 *   VZ_MODE_STREAM : global tensors (embedding / final norm) are resident; every layer is streamed
 *                    from storage with O_DIRECT into a ring of R buffers by I/O threads, once per
 *                    forward pass (VOID STORAGE + DATAFLOW engines). For MoE layers only the dense part
 *                    (norms, attention, router) is streamed; experts are read on demand, only those the
 *                    router selects, into an LRU expert cache of `expert_cache` slots.
 */
#ifndef VZ_LLM_H
#define VZ_LLM_H
#include <stddef.h>
#include <stdint.h>

#define VZM1_MAGIC 0x4D315A56u /* "VZ1M" */
enum { VZ_DT_F32 = 0, VZ_DT_Q8 = 1, VZ_DT_Q4 = 2 };
enum { VZ_MODE_RAM = 0, VZ_MODE_STREAM = 1 };
#define VZ_GROUP 64

#pragma pack(push, 1)
typedef struct {
    uint32_t magic, version;
    uint64_t data_offset, table_end;
    uint32_t json_len;
    uint32_t arch, wtype, n_tensors, n_layers, d_model, n_heads, n_kv, head_dim, d_ff, vocab, max_pos, tie;
    double rope_theta, rms_eps;
    uint32_t qkv_bias, bos, eos, group;
    /* appended for MoE (zero in files written before -> dense model) */
    uint32_t n_experts, top_k, norm_topk, qk_norm, exp_ff;
} vzm_header;

typedef struct {
    char name[64];
    uint32_t dtype, ndim;
    uint64_t shape[4];
    int32_t layer;
    uint32_t reserved;
    uint64_t offset, nbytes, fnv64;
    uint8_t pad[192 - 136];
} vzm_entry;
#pragma pack(pop)

/* a weight matrix [M][K] (or a vector [M] when K == 0) resolved to memory */
typedef struct {
    int dtype, M, K;
    const uint8_t *w;        /* F32: float[M*K]; Q8: u8[M*K]; Q4: u8[M*K/2] */
    const uint16_t *scale;   /* f16 [M][K/64] (quantised only) */
    const uint16_t *mins;    /* f16 [M][K/64] */
} vz_tensor;

typedef struct vz_llm vz_llm;
typedef void (*vz_dump_fn)(const char *name, int layer, const float *data, int64_t n, void *user);

/* open / close */
vz_llm *vz_llm_open(const char *path, int mode, int max_seq, int io_threads, int ring);
/* MoE only: number of expert blocks kept in RAM (default n_experts). When slots >= n_layers the cache is
 * partitioned evenly per layer (LRU inside each partition); otherwise one global LRU. */
void vz_llm_set_expert_cache(vz_llm *m, int slots);
void vz_llm_close(vz_llm *m);
const vzm_header *vz_llm_header(const vz_llm *m);

/* run T tokens at positions [pos, pos+T). logits: [T][vocab] if all_logits else [vocab] (last token).
 * Returns 0 on success. KV cache entries at positions >= pos are overwritten. */
int vz_llm_forward(vz_llm *m, const int32_t *tokens, int T, int pos, float *logits, int all_logits);
void vz_llm_set_dump(vz_llm *m, vz_dump_fn fn, void *user);

/* sampling: temperature <= 0 -> greedy argmax. top_p in (0,1]. rng: SplitMix64 state (updated). */
int vz_sample(const float *logits, int n, float temperature, float top_p, uint64_t *rng);

/* statistics since open (or last reset): see vz_llm.c for the order of fields */
#define VZ_NSTATS 15
void vz_llm_stats(const vz_llm *m, double out[VZ_NSTATS]);
void vz_llm_reset_stats(vz_llm *m);

/* integrity: recompute the checksum of every tensor (reads the file). Returns #mismatches. */
int vz_llm_verify(vz_llm *m);
uint64_t vzm_checksum(const void *buf, size_t n);

/* ---- ops exposed for unit tests (tests/test_ops.py) ---- */
void vz_matmul(const vz_tensor *W, const float *X, int T, float *Y);          /* Y[T][M] = X[T][K] W^T */
int vz_matmul_blob(int dtype, const uint8_t *blob, int M, int K, const float *X, int T, float *Y);
void vz_rmsnorm(const float *x, const float *w, int n, double eps, float *out);
void vz_rope(float *v, int n_heads, int head_dim, int pos, double theta);
void vz_dequant_row(const vz_tensor *W, int row, float *out);

#endif
