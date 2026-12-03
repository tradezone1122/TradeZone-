# S4 — Operations for recent model families (VZX v2)

**What this is:** CPU reference kernels and VOID ISA opcodes. It is not hardware, and it is not a claim that any
model runs; S5 has the Kimi status.

## Opcodes (VZX version 2; every v0/v1 program loads and runs unchanged)
| Op | Meaning | State / cache kept by the runtime |
|---|---|---|
| `LATT` (13) | Linear attention per head with state S[dk][dv]. Per token: optional per-key-channel decay exp(g); mode 0 `S += k vᵀ`; mode 1 (gated delta rule, KDA / Gated DeltaNet form) `u = β (v − Sᵀk), S += k uᵀ`; output `o = Sᵀ q`. T = 1 is the **state update**; T > 1 is the **state scan**. | S per layer: H·dk·dv f32. It is reset at pos 0. Runs must be contiguous: a run at another position is **refused** (rc −24), because a recurrent state cannot be rewound. A non-finite state is reported (rc −25) and cleared. |
| `MLA` (14) | Multi-head latent attention, absorbed form. `ql = W_UKᵀ q_nope`, `score = (ql·c + q_rope·k_rope)/√(dn+dr)`, causal softmax, `ctx = Σ p c`, `out = W_UV ctx`. | **Latent KV cache** per layer: (r + dr) f32 per position (Kimi: 576 values instead of 96·320 for full MHA). |
| `SATT` (15) | DSA sparse attention. Indexer score `I(t,s) = Σ_h w_h ReLU(qI_h · kI_s)`, then top-k positions (ties to the lower position), then attention over those positions only, on the KV written by `KVW`. With top-k ≥ context it is **bit-identical** to `ATT` (tested). | Index-key cache per layer: dI f32 per position. |
| `SROUTE` (16) | Sigmoid routing. `s = σ(logit)`, choice = s + correction bias, optional group-limited selection (group score = sum of the top-2 in the group), top-k, weight = s (without bias), renormalise, × routed scaling factor. Output feeds `DSP` like `ROUTE`. | — |
| shared experts | No new op: a dense SwiGLU MLP (`QMV`, `MAP`) added to the `DSP` output (tested end to end). | — |

Kernels: `src/vz_ops2.c` (scalar C, double-precision softmax normalisers like `ATT`). The loader validates geometry,
shapes, rows, weights, the delta rule's beta, group parameters, E ≤ 4096 and state size ≤ 64 Mi floats. All per-layer
state and caches are counted against `VZ_RT_REG_LIMIT_MB` before anything is allocated. Assembler:
`tools/voidc/vzx.py` (`V2_OPS`, version chosen automatically).

## Verification (`tests/test_ops2.py`, 17 tests: 17 OK)
Each kernel is checked against an **independent float64 numpy formulation**, not against a transcription of the C loop:
* **Linear attention:** checked against the matrix form `S ← (I − β k kᵀ) diag(a) S + β k vᵀ`, both modes, with and
  without decay. Mode 0 is also checked against the **parallel (non-recurrent)** form
  `o_t = Σ_s (q_t ⊙ Π decay · k_s) v_s`. The scan is bit-identical to T single-token updates. In a 2000-token delta-rule
  scan with unit keys the state stays bounded. An overflowing state is reported as an error, not returned.
* **MLA:** absorbed kernel vs the **non-absorbed** form (k_nope = c W_UKᵀ, v = c W_UVᵀ, ordinary attention), with and
  without the rope part; extreme scores (×30) stay finite.
* **DSA:** the selected positions equal numpy's top-k; the attention output equals **masked dense attention**; with a
  short context every position is selected.
* **Sigmoid routing:** four configurations (with and without bias and groups, k = E) equal a numpy argsort
  implementation; bad group / k arguments are refused.
* **End to end through VZX v2 programs in the runtime:**
  * linear-attention state carried across 3 runs (prefill 6, then 2 + 2), and a rewind is refused;
  * MLA latent cache across 3 runs; the cache size is exactly (r + dr)·4 bytes per position;
  * a swapped W_UK / W_UV is refused at run time;
  * SATT across 2 runs;
  * SATT with a dense top-k is bit-identical to ATT;
  * SROUTE → DSP over the tiny OLMoE's real expert tensors plus a shared expert equals an independent numpy MoE;
  * malformed v2 programs are refused, and a v2 opcode in a v1 program is refused.

Existing suites after the change: test_void_isa 7/7, test_security 10/10 (incl. the libFuzzer cases), test_void_tiny,
test_voidc 9/9 — OK.

## Speed (MEASURED, scalar reference kernels, 1 thread) and memory (arithmetic), Kimi dimensions — `results/s4/ops2_bench.json`
| Op | Size | Time |
|---|---|---|
| LATT delta rule, 96 heads × 128 × 128 | 1 token / 256-token scan | 4.6 ms / 3.2 ms per token |
| MLA decode, 96 heads, latent 512 + rope 64 | context 1024, 1 query | 56 ms |
| DSA select, indexer 32 × 128 | context 8192, top-2048 | 25 ms |
| Sparse attention over top-2048 | 8 heads × 128 | 4.4 ms |
| SROUTE, 896 experts, top-16 | per token | 13 µs |

Per-layer memory: the KDA state is 6.3 MB, **constant in context**. The MLA latent cache is 2 304 B per token, against
122 880 B for full MHA KV (53× less). The DSA index cache is 512 B per token. For Kimi at 128 k context in f32,
69 KDA states + 24 latent caches + 24 index caches = 9.3 GB.

These kernels are references for correctness; they are not optimised. Next steps are a vectorised or threaded
LATT/MLA, a chunked parallel scan for prefill, and bf16/int8 caches.

## Not done in S4 (needed by Kimi, see S5)
* the KDA **short causal depthwise convolution** (k = 4) on q/k/v with its rolling state;
* the KDA **gate parameterisation** (`A_log`, `dt_bias`, `f_a/f_b` low-rank gate, `b_proj` → β) and output gate / o_norm;
* the **`situ` activation** (its definition is in Moonshot's modelling code, which is not in the checkpoint repository);
* the **attention-residual** blocks (`attn_res_block_size`, `*_res_proj`, `*_res_norm`);
* the **latent MoE** (`routed_expert_down/up_proj`, `routed_expert_norm`) as a program.
