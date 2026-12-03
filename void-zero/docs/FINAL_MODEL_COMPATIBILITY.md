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

## 2. Kimi K3.1 Pro — audit questions answered
Source: the real `config.json` and file list of `moonshotai/Kimi-K3.1-Pro` (revision `80aff651e9b2`), saved in
`results/final/`. **Weights were not downloaded** (1 561 GB; this VM has 6 GB of free disk).
| Question | Answer | Status |
|---|---|---|
| Is its architecture supported? | No. It combines Kimi Delta Attention (linear attention, 69 layers), MLA with DSA sparse attention (24 layers), a latent MoE with 896 routed + 2 shared experts and sigmoid bias-corrected top-16 routing, and a custom `situ` activation. VOID ZERO implements full causal GQA attention and softmax top-k MoE only. | **NOT IMPLEMENTED** |
| Is its model format supported? | Partly: safetensors + BF16 are read by the importer, but the `kimi_k31` tensor layout needs an adapter, and routed experts are MXFP4 (`compressed-tensors`, group 32, E8M0 scales), which VOID cannot read. | **PARTIAL / NOT IMPLEMENTED** |
| Are its quantisation requirements supported? | MXFP4 now exists as a native dtype (S3: VZM, `VQMV` CPU kernel, bit-exact dequantisation, tests on synthetic weights). Not done: reading this checkpoint's `compressed-tensors` packing (no shard available to verify against), MXFP4 RTL lane. | **PARTIAL** |
| Can its memory requirements be handled? | The mechanism exists (streaming, expert cache, predictive prefetch, memory limits; tested with a 27.7 GB file on 15 GB RAM), but a 1 561 GB checkpoint needs ≥ 1.6 TB of fast storage. ~26 GB of expert weights would be read per token without cache hits (derived from the config). | **BLOCKED** (storage) |
| Is expert distribution implemented? | Within one host: experts are partitioned over the banks of one emulated NDP device and cached per layer. Across devices / servers: no. | **PARTIAL** |
| Can the model be compiled and executed? | No: VOID LANG has no constructs for linear / MLA / sparse attention, sigmoid routing, shared experts; no checkpoint is present. | **NOT IMPLEMENTED** + **BLOCKED** |
| What changes are required? | (1) MXFP4 dtype in importer, kernels, ISA and RTL; (2) linear-attention state ops + recurrent-state cache; (3) MLA program + latent KV cache; (4) DSA indexer + sparse attention instruction; (5) sigmoid + bias top-k routing, shared experts, latent expert projections; (6) `situ` in `VMAP`; (7) model adapter + VOID LANG program; (8) ≥ 1.6 TB storage; then the acceptance test in docs/MODEL_SUPPORT.md §3. | — |
**Kimi K3.1 Pro is not compatible and no compatibility is claimed.** No test of it was run.

## 3. Other model families
Llama / Mistral / DeepSeek / Mixtral-style models, multimodal encoders, a built-in tokenizer and multi-node models are
**NOT IMPLEMENTED** (most dense building blocks exist; each needs an adapter, a VOID LANG program and validation).
