# VOID ZERO — FINAL MODEL COMPATIBILITY

"Supported" = a real checkpoint was converted, loaded and validated on this machine. Nothing else is called supported.
Details and the full Kimi analysis: `docs/MODEL_SUPPORT.md`.

## 1. Verified models (all execution on a CPU; no GPU; not on VOID hardware)
| Model | Architecture | Engine | VOID LANG / VZX | Validation | Status |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | dense, GQA 14/2, QKV bias, RoPE, tied embeddings | yes | `lang/qwen2.void` | FP32 logits vs PyTorch 4.4e-6; VZX = engine bit-exact | **COMPLETE** |
| OLMo-1B-0724 | dense, non-affine LayerNorm, QKV clipping | yes | `lang/olmo.void` | layer-wise vs PyTorch; VZX = engine bit-exact | **COMPLETE** |
| OLMoE-1B-7B-0924 | MoE 64 experts top-8, q/k norm, SwiGLU | yes (RAM and streaming) | `lang/olmoe.void` | ≤ 2.4e-6 vs PyTorch, same experts; VZX bit-exact; Q4G64-AW ppl within +1.3…3.6% of Q8 | **COMPLETE** |
Formats: F32, Q8G64, Q4G64, mixed, activation-aware Q4G64. KV: paged F32 / INT8. Tokenizer: external.

### 1a. Whole models on the VOID ZERO engine RTL (HDL-SIM, Verilator; 2026-12-04)
Not hardware: `rtl/vz_engine2.sv` in simulation, cycles only, no clock frequency. Details:
`docs/VOID_ZERO_FULL_MODEL_ENGINE.md`; test `tests/test_full_model_engine.py`.
| Model | Engine (HDL-SIM) | Positions | Tokens = C runtime = C LLM | Engine = device model | Cycles / token | Status |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (Q4) | whole model incl. LM head | 3 prompt + 2 generated | yes [16, 15, 15] | bit-exact | 18.2 M (default build); 7.0 M (QWDW 512, QMW 8) | **PASS** |
| OLMoE-1B-7B (Q4-AW) | whole model, 64 experts / top-8 | 2 prompt + 1 generated | yes [313, 187] | bit-exact | 46–48 M | **PASS** |
| OLMo-1B (Q4 / Q8 mix) | whole model incl. LM head, CLIP (VPU op 20), weight-less LayerNorm, Q8 split layout | 3 prompt + 2 generated | yes [426, 13, 426] | bit-exact | 66.4 M (default build) | **PASS** (Q phase; was NOT RUN) |
| Kimi K3.1 Pro | — | — | — | — | — | **NOT RUN** (no weights; see §2) |

## 2. Kimi K3.1 Pro — status after S3 / S4 / S5 (details: `docs/S5_KIMI_ADAPTER.md`)
Source: the real `config.json`, `model.safetensors.index.json`, tokenizer config, the headers of 4 shards and one
64-row expert slice (HTTP range reads). **Weights were not downloaded** (1 560 GB; blocker B3 / B6).
| Question | Answer | Status |
|---|---|---|
| Is its architecture supported? | Building blocks now exist in VZX v2 (S4): linear-attention state update (`LATT`, core recurrence), `MLA` with latent KV cache, sparse attention `SATT`, sigmoid + bias routing `SROUTE`, shared experts. **Missing**: KDA conv1d / gate / q-k L2 norm / output gates, DSA over the latent cache, the `situ` activation (definition not available), attn-res projections, a full program. | **PARTIAL** |
| Is its model format supported? | Adapter `tools/vz_kimi.py`: tensor plan covers the real index exactly (497 172 tensors, 0 missing / unexpected); 10 835 real header entries match (dtype + shape). MXFP4 compressed-tensors → `VZ_DT_MXFP4` repack equals an independent packer bit-for-bit; nibble order is a documented assumption. | **PARTIAL** (metadata level; no shard converted) |
| Quantisation | MXFP4 native dtype in VZM + CPU kernel (S3). No MXFP4 RTL lane (architecture review §8). | **PARTIAL** |
| Memory | 25.8 GB of routed-expert reads per token (MXFP4); cache + state 0.74 / 9.3 / 71 GB at 4k / 128k / 1M. Needs ≥ 1.6 TB storage. | **BLOCKED** (storage, B6) |
| Expert distribution | S6 multi-process runtime places layer ranges on devices (CPU processes); S2 simulator models expert-parallel placement. RTL MoE engine handles E = 896, k = 16 routing (HDL simulation). | **PARTIAL** |
| Compiled and executed? | A **Kimi-shaped** MoE block (random weights, SiLU standing in for `situ`) runs in VZX v2 and matches float64 numpy (rtol 2e-3). The real model: no. | **NOT RUN** |
**Kimi K3.1 Pro is not supported and no support is claimed. No Kimi weights were executed.**

## 3. Other model families
Llama / Mistral / DeepSeek / Mixtral-style models, multimodal encoders, a built-in tokenizer and multi-node models are
**NOT IMPLEMENTED** (most dense building blocks exist; each needs an adapter, a VOID LANG program and validation).
