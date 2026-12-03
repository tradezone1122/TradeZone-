# VOID ZERO — Model Support

"Supported" below means: a real checkpoint was converted, loaded and validated on this machine (logits vs a
PyTorch reference and/or bit-exact VOID LANG vs engine). Nothing is declared supported without that.

## 1. Validated models
| Model | Architecture features | Engine (C) | VOID LANG program | Validation | Docs |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | dense, GQA (14 q / 2 kv heads), QKV bias, RMSNorm, RoPE, tied embeddings | SUPPORTED | `lang/qwen2.void` — SUPPORTED | FP32 logits vs PyTorch 4.4e-6; VOID = engine bit-exact | 06, 10A |
| OLMo-1B-0724 | dense, LayerNorm without affine, QKV clipping, untied head | SUPPORTED | `lang/olmo.void` — SUPPORTED | layer-wise vs PyTorch; VOID = engine bit-exact | 10A |
| OLMoE-1B-7B-0924 | MoE 64 experts top-8, q/k RMSNorm, SwiGLU experts, router | SUPPORTED (RAM + streaming, 15 GB RAM with a 27.7 GB FP32 file) | `lang/olmoe.void` — SUPPORTED | layer-wise vs PyTorch ≤ 2.4e-6, same experts 100%; VOID = engine bit-exact | 06, 09_1 |
Weight formats: F32, Q8G64, Q4G64 (asymmetric, group 64, f16 scale/min), mixed per tensor, and activation-aware
Q4G64 (`--awq-stats`, same file format, docs/QUANTIZATION_REPORT.md). Checkpoint input dtypes: BF16, F16, F32
safetensors. KV: F32 (exact) or INT8 paged. Tokenizers: token ids are produced by the Hugging Face tokenizer of each
model (the engine works on ids).

## 2. Not supported (no implementation)
| Feature | Status |
|---|---|
| Other architectures (Llama, Mistral, Mixtral, DeepSeek, …) | NOT IMPLEMENTED — an adapter in `tools/vz_import.py` + a VOID LANG program each; most building blocks exist |
| MXFP4 / FP8 / NF4 weight formats | MXFP4: PARTIAL (S3: VZM dtype, CPU kernel, importer quantiser and a blocks/scales repack; bit-exact dequantisation; no real MXFP4 checkpoint imported, no RTL lane). FP8 / NF4: NOT IMPLEMENTED |
| MLA, sliding-window, sparse / indexer-based attention | NOT IMPLEMENTED (only full causal GQA attention) |
| Shared experts, expert groups, auxiliary-loss-free routing biases | NOT IMPLEMENTED |
| Multimodal encoders (vision / audio) | NOT IMPLEMENTED |
| Built-in tokenizer | NOT IMPLEMENTED (ids from external tokenizer) |
| Models > 1 machine's storage, multi-node | NOT IMPLEMENTED |

## 3. Requested model: "Kimi K3.1 Pro" — **NOT SUPPORTED** (architecture verified from metadata; execution BLOCKED)
Final audit: the public repository `moonshotai/Kimi-K3.1-Pro` (revision `80aff651e9b2`) was found. Only its **metadata**
was downloaded (`config.json`, file list with sizes: `results/final/kimi_k31_pro_config.json`,
`results/final/kimi_k31_pro_repo_info.json`). **No weights were downloaded, converted, loaded or run.** The facts
below come from that metadata; everything about execution is therefore BLOCKED / NOT IMPLEMENTED.

| Property (from config.json / repo metadata) | Value |
|---|---|
| Checkpoint | 96 safetensors shards, **1 561 GB** total; parameters reported: 2.72 T U8 (packed MXFP4), 57.4 B BF16, 11 M F32 |
| Type | `KimiK31ForConditionalGeneration` (image-text-to-text), text model `KimiLinearForCausalLM`, **custom code** (`trust_remote_code`) |
| Layers / width / vocab / context | 93 layers, hidden 7168, vocab 163 840 (tiktoken), max positions 1 048 576 |
| Attention | **hybrid**: 69 layers Kimi Delta Attention (linear attention, 96 heads × 128, short convolution k = 4, gates) + 24 layers **MLA** (q-LoRA 1536, kv-LoRA 512, RoPE 64 + NoPE 128, v 128, output gate) with **DSA** sparse attention (indexer 32 heads × 128, top-2048 positions) |
| FFN | layer 0 dense (intermediate 33 792); layers 1–92 **MoE: 896 routed experts, 16 per token, 2 shared experts**, sigmoid router, `noaux_tc` (bias-corrected top-k), renormalised; **latent MoE**: routed experts work in a 3 584-wide latent space with BF16 up/down projections (7168 ↔ 3584), expert intermediate 3072 — *interpretation of the config field names; the modelling code was not reviewed* |
| Activation | `situ` (β = 4, linear β = 25) — defined in the repository's custom code, not reviewed here |
| Quantisation | routed experts **MXFP4** (E2M1 values, group 32, uint8 power-of-two scale, symmetric); attention, shared experts, dense MLP, router, latent projections, lm_head, vision tower **BF16** |
| Vision | 27-layer vision tower (hidden 1024, patch 14) + projector |
Derived from the config (arithmetic, not measured): routed-expert parameters per token ≈ 16 × 3 × 3584 × 3072 × 92 ≈
48.6 B → **≈ 26 GB of MXFP4 expert weights read per generated token** when nothing is cached, plus the BF16
attention / shared parts (57 B BF16 parameters = 115 GB in total, read per token in proportion to the layers' size).

### Gap analysis (VOID ZERO today vs this model)
| Requirement | VOID ZERO today | Status | What is needed |
|---|---|---|---|
| Checkpoint format (safetensors, BF16) | importer reads BF16/F16/F32 safetensors | PARTIAL | an adapter for the `kimi_k31` tensor names |
| MXFP4 (E2M1, group 32, E8M0 scale) | `VZ_DT_MXFP4` (S3): VZM dtype, `VQMV` on the CPU, bit-exact dequantisation | PARTIAL | reader for this checkpoint's `compressed-tensors` packing (not verified: no shard downloaded); RTL lane (E2M1 × int8 is not the unsigned-code bit-plane form) |
| Kimi Delta Attention (linear, recurrent state, short conv, gates) | full causal softmax attention only | NOT IMPLEMENTED | new ISA ops (state update / scan, depthwise conv), a recurrent-state cache instead of KV, kernels |
| MLA (low-rank q/kv, decoupled RoPE, output gate) | GQA only | NOT IMPLEMENTED | MLA program in VOID LANG (mostly `VQMV` + norms) + latent KV cache (576 values / token / layer) |
| DSA sparse attention (indexer, top-2048) | — | NOT IMPLEMENTED | indexer + top-k selection + sparse `VATT` variant |
| MoE 896 × top-16, sigmoid + bias top-k, 2 shared experts, latent MoE | softmax top-k, no shared experts, no latent projection | NOT IMPLEMENTED | `VROUTE` variant (sigmoid + correction bias), shared-expert path, latent projections around `VDSP` |
| `situ` activation | SiLU / SwiGLU | NOT IMPLEMENTED | new `VMAP` function once its definition is reviewed |
| Vision tower | — | NOT IMPLEMENTED | vision encoder program (out of scope for text inference) |
| Tokenizer | external ids | PARTIAL | tiktoken model file (in the repository) |
| Memory: 1 561 GB checkpoint | streaming + expert cache + prefetch from SSD (tested with a 27.7 GB file on 15 GB RAM) | **BLOCKED** | ≥ 1.6 TB of fast storage (the 5 TB external SSD path, docs/10C); this VM has **6 GB free disk** and 15 GB RAM |
| Expert distribution over devices | experts partitioned over U units of one emulated NDP device | PARTIAL | multi-device / multi-node expert placement (NOT IMPLEMENTED) |
| Throughput | — | BLOCKED | ~26 GB of expert weights per token without cache hits: at 7 GB/s SSD ≈ 4 s/token before caching; useful speed needs near-memory compute (the VOID hardware objective) |
Verdict: **NOT SUPPORTED.** Not compiled, not executed, no compatibility claim. Running it needs the implementation
items above (≈ 6 new ISA capabilities: MXFP4, linear attention, MLA, sparse attention, sigmoid/shared-expert routing,
`situ`) **and** ≥ 1.6 TB of storage. Acceptance test once both exist: convert → layer-wise comparison with the
reference implementation (≤ 1e-3 relative per layer in BF16, identical expert choices) → perplexity on held-out text →
VOID LANG program bit-exact vs the engine → streaming under a memory limit.
