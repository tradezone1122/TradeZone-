# S5 — Kimi K3.1 Pro adapter (metadata level)

**Status: adapter PARTIAL. The model was NOT converted, NOT loaded and NOT run.**
The checkpoint is 1.56 TB (96 shards). This environment has 252 GB of disk, 15 GB of RAM and no approval to buy storage, so it cannot hold the model (blocker B3).
Only the following were downloaded, all via HTTP range reads: the config, the index, the modelling code, the tokenizer config, the headers of 4 shards, and a 64-row slice of one expert.

## What `tools/vz_kimi.py` does
| Part | Function | Validation |
|---|---|---|
| Config parser | `KimiConfig` | 93 layers = 69 KDA + 24 MLA (+DSA). The config's layer lists are **1-based**; checked against where `kv_b_proj` actually sits in the index (0-based 3, 7, …, 91, 92). |
| Tensor mapping | `tensor_plan`, `plan_names` | Covers the **real** index exactly: 497 172 text tensors, 0 missing, 0 unexpected. |
| Checkpoint metadata | `check_header` | dtype + shape of 10 835 tensors across 4 real shard headers: 0 mismatches. |
| 896 experts / 16 active / 2 shared | plan + `memory` | Shapes w1/w3 [3072, 3584], w2 [3584, 3072] (MXFP4). The shared experts are fused at 6144. |
| Sigmoid routing + bias | VZX `SROUTE` (S4) | Router F32 [896] bias; renormalise; scale. |
| MXFP4 compressed-tensors | `repack_mxfp4` → `VZ_DT_MXFP4` | Matches an independent packer bit-for-bit. A real slice decodes plausibly (std 0.024, every block uses the top codes). |
| Linear attention (KDA) | VZX `LATT` mode 1 + `src/vz_kimi.c` | Recurrence = VZX opcode. conv1d (`vz_k_conv`), the bounded KDA gate (`vz_k_gate`), q/k L2 norm (`vz_k_l2norm`) and the sigmoid-gated o_norm (`vz_k_rmsnorm_gated`) are **C kernels** (not VZX opcodes yet), checked vs float64. |
| MLA + latent KV | VZX `MLA` | 2304 B per token per layer (F32) instead of 122 880 B. |
| DSA | `vz_dsa_select` + `vz_mla_sparse` (C kernel) | Sparse MLA over the **latent** cache; LayerNorm index key (`vz_k_layernorm`). Equals dense MLA bit-for-bit when every position is selected. Not a VZX opcode yet. |
| VOID LANG / VZX program | `program_plan`, `tools/vz_kimi_prog.py` | Marks each op AVAILABLE (VZX opcode) / KERNEL (C kernel only). The complete Kimi-structure program runs end to end on a **tiny random-weight** model (see below). |

## Unknowns (not hidden)
- **`situ` activation: RESOLVED.** Source: vLLM commit 9ec9eff2, `vllm/model_executor/layers/activation.py` `SituAndMul`: `beta*tanh(g/beta)*sigmoid(g) * linear_beta*tanh(u/linear_beta)`, with beta 4.0 and linear_beta 25.0 from config.json. Kernel `vz_k_situ_mul`.
- **MXFP4 nibble order:** low nibble = even element, taken from the compressed-tensors convention. Statistics cannot prove it, because swapping the order produces the same distribution.
- **Attention Residual: RESOLVED.** Source: vLLM `vllm/models/kimi_k3/nvidia/ops/attn_res.py` + `model.py` (Block AttnRes: softmax over completed-block summaries and the running prefix; logit = RMSNorm(v)·(norm_w ⊙ proj_w); block written every 12 layers; applied before attention, before the FFN and once at the end). Kernel `vz_k_attn_res`.
- **RoPE scaling (YaRN?):** not reviewed.

## Memory (from `results/s5/kimi_adapter_report.json`)
- Checkpoint: 1 560 GB (2.78 T params; 1 446 GB of that is MXFP4 experts).
- Routed-expert bytes read per token: 25.8 GB (MXFP4).
- Fixed KDA state: 0.43 GB. Cache plus state: 0.74 GB at 4k context, 9.3 GB at 128k, 71 GB at 1M.
- **Required files:** all 96 shards plus the tokenizer.
- **Required hardware:** ≥1.6 TB of storage (the 5 TB SSD, B6), and an expert-streaming path at a bandwidth that sets the speed.

## Tests — `tests/test_kimi_adapter.py` (9/9 PASS)
- Config.
- 1-based layer lists.
- Full index coverage.
- Real headers.
- Memory arithmetic.
- MISSING ops flagged.
- MXFP4 repack vs the independent packer.
- Real slice.
- **A Kimi-shaped MoE block through VZX v2** (sigmoid routing + bias, latent down + norm, 8 MXFP4 experts, latent up, fused shared experts) vs float64 numpy: rtol 2e-3.
  - This proves the dataflow. It does **not** prove Kimi's exact FFN, because SiLU stands in for `situ`.

## Kimi completion (A-directive follow-up) — `tests/test_kimi_ops.py` (7/7 PASS)
- Every kernel vs an independent float64 numpy formulation (rel < 1e-5); conv: incremental (prefill + decode steps) == prefill, bit-exact.
- **Complete Kimi-structure program** (`tools/vz_kimi_prog.py`): 7 layers (KDA ×4, DSA ×3), AttnRes block 3, dense SiTU layer 0, latent MoE with
  sigmoid routing + bias, 8 experts top-3, 2 shared experts, final AttnRes, lm_head — tiny sizes, RANDOM weights.
  Logits vs float64: rel 5.3e-6; DSA selections and routing identical; sparse selection exercised; decode after prefill == prefill (6.5e-6).
- This proves the **operations and their order**; it is **not** Kimi (no checkpoint, random weights, tiny sizes).

## Not supported (to run the real model)
- The new kernels are not yet VZX opcodes of the runtime interpreter / VOID LANG front-end (they are driven from Python).
- Converting 1.5 TB on a machine with the storage for it (≥ 1.6 TB needed; not available here) — **BLOCKED**.
- An end-to-end test on the real checkpoint — **BLOCKED** for the same reason. No claim that Kimi runs.
- MLA uses NoPE (`mla_use_nope = true`); RoPE scaling therefore does not apply to MLA layers. Not separately reviewed for other paths.
