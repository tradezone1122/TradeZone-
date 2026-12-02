/*
 * VOID ZERO — language-model runtime (VOID NEURAL + AI EXECUTION engines, v1).
 *
 * Executes a decoder-only transformer stored in a VZM v1 file (see tools/vz_import.py).
 * Every arithmetic operation of the model (embedding, RMSNorm, RoPE, GQA attention with KV cache,
 * SwiGLU MLP, residuals, LM head, sampling) is implemented here in C. No external inference
 * library is used. Tokenisation is done by the caller (see tools/vz_lib.py).
 *
 * Supported architectures: arch 1 = Qwen2 (dense, q/k/v bias), arch 2 = OLMoE (sparse MoE, q/k RMSNorm),
 * arch 3 = OLMo (dense, non-parametric LayerNorm, q/k/v clipping).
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
enum { VZ_DT_F32 = 0, VZ_DT_Q8 = 1, VZ_DT_Q4 = 2, VZ_DT_MXFP4 = 3 };
/* S3: MXFP4 (OCP Microscaling v1.0): blocks of VZ_MX_BLOCK FP4 E2M1 elements sharing one E8M0 scale 2^(e-127)
 * (e = 255: NaN). Blob layout: codes u8[M][K/2] (element 2i = low nibble, 2i+1 = high nibble) | pad64 | e8 u8[M][K/32].
 * Used for linear weights only (not for the token embedding or the LM head). */
#define VZ_MX_BLOCK 32
enum { VZ_MODE_RAM = 0, VZ_MODE_STREAM = 1 };
enum { VZ_KV_F32 = 0, VZ_KV_Q8 = 1 };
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
    /* appended for OLMo (zero in older files -> RMSNorm, no clipping) */
    uint32_t norm_type;      /* 0 = RMSNorm with weight, 1 = LayerNorm without affine parameters */
    float clip_qkv;          /* > 0: clamp q, k, v to [-clip, clip] */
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
    const uint8_t *e8;       /* MXFP4 only: E8M0 block scales [M][K/32] */
} vz_tensor;

typedef struct vz_llm vz_llm;
typedef void (*vz_dump_fn)(const char *name, int layer, const float *data, int64_t n, void *user);

/* open / close */
vz_llm *vz_llm_open(const char *path, int mode, int max_seq, int io_threads, int ring);
/* lazy = 1 (stream mode): do not load the embedding table and allocate only a 1-slot expert cache, so a
 * tight memory budget is never exceeded before vz_llm_set_plan() is applied. */
vz_llm *vz_llm_open_ex(const char *path, int mode, int max_seq, int io_threads, int ring, int lazy);
/* VOID MEMORY ENGINE (stream mode). Apply a residency plan; may be called between forwards.
 *   dense_resident[L] : 1 = keep the layer's dense part (norms, attention, router / dense MLP) in RAM; it is
 *                       read from storage on first use (checksum-verified) and never again; 0 = stream it.
 *                       Turning a layer off frees (evicts) its copy.
 *   expert_slots[L]   : expert-cache slots for each layer (MoE; >= 1 each), NULL = keep current cache.
 *   embd_resident     : 0 = the token-embedding table stays on disk and each token reads only its own row
 *                       (ignored for tied embeddings, which double as the LM head).
 * Returns 0 on success. */
int vz_llm_set_plan(vz_llm *m, const int *dense_resident, const int *expert_slots, int embd_resident);
int vz_llm_preload(vz_llm *m);                 /* load all planned resident layers now; returns count */
int vz_llm_verify_resident(vz_llm *m);         /* re-check checksums of resident layers; returns #bad tensors */
void vz_llm_layer_stats(const vz_llm *m, double *dense_reads, double *dense_bytes, double *exp_reads, double *exp_bytes);
uint64_t vz_llm_layer_bytes(const vz_llm *m, int layer, uint64_t *expert_bytes);
/* Expert prefetch (stream mode, MoE, single-token decode steps). After layer l finishes, predict the experts
 * of layer l+lookahead and read the top-n not yet cached, in background threads, into that layer's cache
 * partition. mode 0 = off; 1 = pre-gating (that layer's router applied to the current residual stream; the
 * layer's dense part must be resident); 2 = table: score[e] = sum over experts j chosen at layer l of
 * table[l][j][e] (float [L][E][E]; frequency or co-occurrence statistics). Predictions are only hints: the
 * real router decides, missing experts are read synchronously as before, results are bit-identical. */
int vz_llm_set_prefetch(vz_llm *m, int mode, int lookahead, int topn, int threads, const float *table);
/* Phase 8 runtime monitor. layer[L][8] = {expert hits, expert misses, expert bytes read, expert sync-load
 * seconds, dense reads, dense bytes read, dense load seconds, expert slots}; global[8] = {sum of expert read
 * latencies (s), number of expert reads, max read latency (s), KV positions used, KV bytes per position,
 * KV positions allocated, dense layers resident, trace tokens recorded}. */
int vz_llm_monitor(const vz_llm *m, double *layer, double *global);
void vz_llm_monitor_reset(vz_llm *m);
/* online expert-selection trace (MoE): ring buffer of the last `cap` tokens' top-k selections per layer */
int vz_llm_trace_enable(vz_llm *m, int cap);
int vz_llm_trace_read(vz_llm *m, int16_t *out, int max_tokens);   /* [n][L][K], oldest first; clears */
/* resize per-layer expert partitions keeping the most recently used cached experts (no flush) */
int vz_llm_resize_experts(vz_llm *m, const int *new_slots);
/* Phase 8 memory safety. A non-zero limit makes the engine REFUSE (not attempt) any allocation that would push
 * its managed memory (globals + ring + resident dense + expert cache + recovery buffer + KV reservation) over
 * the limit; vz_llm_set_plan checks the whole plan before allocating. Refusals and failures leave a reason in
 * vz_llm_last_error(). Reads are retried; a resident layer that cannot be allocated is served through a
 * temporary buffer (recovery path); a layer whose checksum stays wrong is reported (forward returns -4). */
void vz_llm_set_mem_limit(vz_llm *m, uint64_t bytes);
uint64_t vz_llm_engine_mem(const vz_llm *m);
const char *vz_llm_last_error(const vz_llm *m);
int vz_llm_set_kv_reserve(vz_llm *m, int positions);
/* KV cache: paged (page_positions per page, allocated when first written, freed by kv_release), stored as
 * float32 (exact) or int8 with one float scale per (position, kv head) ("q8", ~4x smaller, approximate).
 * set_kv discards the current cache. */
int vz_llm_set_kv(vz_llm *m, int type, int page_positions);
int vz_llm_kv_release(vz_llm *m, int keep_positions);
/* KV sessions: independent sequences sharing one loaded model. Session 0 exists from open. new returns an id
 * (1..VZ_MAX_SESSIONS-1) or < 0; switch makes a session active for forward / kv_write / attention / kv_release
 * (pointer swap, KV never copied); free releases an inactive session's pages. set_kv is refused while sessions
 * other than 0 exist. Not thread-safe: one forward at a time per vz_llm (callers serialise, tools/vz_serve.py). */
#define VZ_MAX_SESSIONS 64
int vz_llm_kv_session_new(vz_llm *m);
int vz_llm_kv_session_switch(vz_llm *m, int id);
int vz_llm_kv_session_current(const vz_llm *m);
int vz_llm_kv_session_free(vz_llm *m, int id);
int vz_llm_kv_session_used(const vz_llm *m, int id);
/* LM head (stream mode, untied heads): 0 resident; 1 streamed every token (exact, bit-identical, head not
 * resident); 2 exact top-K: hot rows resident, other rows computed only when their Cauchy-Schwarz bound can
 * reach the K-th best logit -> top-K tokens and logits exact, rows proven lower are -inf. Releases the
 * resident head. stats: {calls, rows computed, head bytes read}. */
int vz_llm_set_head_mode(vz_llm *m, int mode, const int *hot_ids, int n_hot, int topk);
void vz_llm_head_stats(const vz_llm *m, double out[3]);   /* forwards beyond it return -5 with a reason */
void vz_llm_inject_fault(int kind, int count);   /* tests: 1 = next N reads fail, 2 = next N dense loads corrupted */
/* MoE only: number of expert blocks kept in RAM (default n_experts). When slots >= n_layers the cache is
 * partitioned evenly per layer (LRU inside each partition); otherwise one global LRU. */
void vz_llm_set_expert_cache(vz_llm *m, int slots);
void vz_llm_close(vz_llm *m);
const vzm_header *vz_llm_header(const vz_llm *m);

/* run T tokens at positions [pos, pos+T). logits: [T][vocab] if all_logits else [vocab] (last token).
 * Returns 0 on success. KV cache entries at positions >= pos are overwritten. */
int vz_llm_forward(vz_llm *m, const int32_t *tokens, int T, int pos, float *logits, int all_logits);
/* S1: batched decoding across KV sessions. Row t = one token of session sess[t] (distinct sessions) at that
 * session's next position; logits [n][vocab]. Matrix multiplies run once over all n rows; results per row are
 * identical to a single forward of that session alone. The current session is unchanged afterwards. */
int vz_llm_forward_batch(vz_llm *m, const int32_t *tok, const int *sess, int n, float *logits);
void vz_llm_set_dump(vz_llm *m, vz_dump_fn fn, void *user);

/* Phase 8.1 — near-data expert execution hook. When set, every MoE layer hands the expert computation to fn
 * instead of loading expert weights: n_exp experts (ascending ids), counts[i] assignments for expert i,
 * assignments listed expert by expert: tok[j] (token index in [0,T)), w[j] (gate weight). xn: [T][d] inputs.
 * fn must write out[T][d] = sum over assignments, in the given order, of w[j] * expert(xn[tok[j]]), using the
 * same kernels as the engine for a bit-identical result, and return 0; non-zero -> the engine falls back to its
 * local path for that layer (counted). vz_llm_offload_stats: calls, fallbacks, bytes to / from the device. */
typedef int (*vz_expert_offload_fn)(void *user, int layer, int n_exp, const int *experts, const int *counts,
                                    const int *tok, const float *w, const float *xn, int T, int d, float *out);
void vz_llm_set_expert_offload(vz_llm *m, vz_expert_offload_fn fn, void *user);
void vz_llm_offload_stats(const vz_llm *m, double out[4]);
/* Phase 8.1: run the selected experts of a layer in parallel (one thread per expert) when T <= 16, instead of
 * parallelising each small matrix over all threads. Bit-identical results. Default on; 0 = phase-8 behaviour. */
void vz_llm_set_expert_parallel(vz_llm *m, int on);
/* file extent [off, off+len) holding expert e of layer l (gate, up, down), and its three tensors resolved
 * inside a buffer holding exactly those bytes (verify != 0: check the tensors' checksums, -3 on mismatch) */
int vz_llm_expert_extent(const vz_llm *m, int l, int e, uint64_t *off, uint64_t *len);
/* Phase 9: resolve a tensor by its VZM name (RAM mode only in v0). 0 ok, -1 unknown name, -2 not resident */
int vz_llm_tensor(const vz_llm *m, const char *name, vz_tensor *out);
/* Phase 10B — storage-streaming access for external executors (VOID runtime). These use the engine's own
 * residency plan, streaming ring (O_DIRECT, read-ahead threads), expert LRU cache, memory limit, retries and
 * checksums; nothing is duplicated.
 *   tensor_index/layer : table lookup (layer -1 = global tensor)
 *   global_tensor      : resident global tensors (final norm, LM head, embedding if resident); -3/-4 if not resident
 *   layer_acquire      : base pointer for layer l's tensors (resident copy or streamed slot); layers that stream must
 *                        be acquired in plan order and released (layer_release) exactly like vz_llm_forward does
 *   tensor_at          : resolve tensor idx inside an acquired base
 *   embed_rows         : embedding rows (reads only the needed rows when the table is not resident)
 *   expert_chunk / experts_acquire : expert-cache partition size of layer l, and acquiring n experts (buf[i] holds the
 *                        bytes of expert ids[i]'s extent, for vz_llm_expert_tensors)
 *   stream_resync      : restart the read-ahead after a failed step */
int vz_llm_tensor_index(const vz_llm *m, const char *name);
int vz_llm_tensor_layer(const vz_llm *m, int idx);
int vz_llm_tensor_at(const vz_llm *m, int idx, const uint8_t *base, vz_tensor *out);
int vz_llm_global_tensor(const vz_llm *m, int idx, vz_tensor *out);
const uint8_t *vz_llm_layer_acquire(vz_llm *m, int l);
void vz_llm_layer_release(vz_llm *m, int l);
int vz_llm_stream_resync(vz_llm *m);
int vz_llm_embed_rows(vz_llm *m, const int32_t *ids, int T, float *out);
int vz_llm_expert_chunk(const vz_llm *m, int l);
/* phase 10E: predictive expert prefetch for external executors (see vz_llm.c) */
int vz_llm_prefetch_hint(vz_llm *m, int l, const float *x, int T);
void vz_llm_prefetch_observe(vz_llm *m, int l, const int *sel, int T);
/* phase 10E: the engine's paged KV cache (F32 exact / INT8 approximate, vz_llm_set_kv) for external executors */
int vz_llm_kv_write(vz_llm *m, int l, int pos, int T, const float *k, const float *v);
int vz_llm_attention(vz_llm *m, int l, const float *q, int T, int pos, float *out);
int vz_llm_experts_acquire(vz_llm *m, int l, const int *ids, int n, const uint8_t **buf);
int vz_llm_expert_tensors(const vz_llm *m, int l, int e, const uint8_t *buf, int verify, vz_tensor out[3]);

/* sampling: temperature <= 0 -> greedy argmax. top_p in (0,1]. rng: SplitMix64 state (updated). */
int vz_sample(const float *logits, int n, float temperature, float top_p, uint64_t *rng);

/* statistics since open (or last reset): see vz_llm.c for the order of fields */
#define VZ_NSTATS 34
void vz_llm_stats(const vz_llm *m, double out[VZ_NSTATS]);
void vz_llm_reset_stats(vz_llm *m);

/* integrity: recompute the checksum of every tensor (reads the file). Returns #mismatches. */
int vz_llm_verify(vz_llm *m);
uint64_t vzm_checksum(const void *buf, size_t n);

/* ---- ops exposed for unit tests (tests/test_ops.py) ---- */
void vz_matmul(const vz_tensor *W, const float *X, int T, float *Y);          /* Y[T][M] = X[T][K] W^T */
int vz_matmul_blob(int dtype, const uint8_t *blob, int M, int K, const float *X, int T, float *Y);
/* phase 16: 1 if the optional AMX-INT8 path is active (built with AMX support, VZ_AMX=1, kernel permission granted) */
int vz_amx_active(void);
void vz_rmsnorm(const float *x, const float *w, int n, double eps, float *out);
void vz_layernorm_noaffine(const float *x, int n, double eps, float *out);
void vz_rope(float *v, int n_heads, int head_dim, int pos, double theta);
void vz_dequant_row(const vz_tensor *W, int row, float *out);

#endif
