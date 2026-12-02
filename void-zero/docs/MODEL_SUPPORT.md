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
| MXFP4 / FP8 / NF4 weight formats | NOT IMPLEMENTED (only F32 / Q8G64 / Q4G64) |
| MLA, sliding-window, sparse / indexer-based attention | NOT IMPLEMENTED (only full causal GQA attention) |
| Shared experts, expert groups, auxiliary-loss-free routing biases | NOT IMPLEMENTED |
| Multimodal encoders (vision / audio) | NOT IMPLEMENTED |
| Built-in tokenizer | NOT IMPLEMENTED (ids from external tokenizer) |
| Models > 1 machine's storage, multi-node | NOT IMPLEMENTED |

## 3. Requested model: "Kimi K3.1 Pro" — **NOT SUPPORTED / BLOCKED**
The directive asks for an audit of this model (MoE, MXFP4, BF16 tensors, attention variants, an indexer, KV, tokenizer,
multimodal components). **No checkpoint, configuration or tokenizer of a model with this name is available in this
environment** (no network access to model hubs; nothing under `/home/user/models`), and its architecture could not be
verified from any source here. Therefore:
* No claim is made about its architecture, size or tensor layout; the feature list above is taken from the directive,
  not verified.
* Support status: **NOT SUPPORTED**. Blocked on: the checkpoint (safetensors + `config.json` + tokenizer) being
  available on this machine.

Gap analysis against the features the directive lists (what VOID ZERO would need, independent of the exact model):
| Listed feature | VOID ZERO today | Needed |
|---|---|---|
| MoE | top-k routing, expert streaming, expert cache, prefetch | shared experts / routing bias / group-limited routing if the model uses them |
| MXFP4 weights | no | a dequantising import path (MXFP4 → Q4G64/Q8G64, quality to be measured) or a native MXFP4 kernel (+ `VQMV` dtype) |
| BF16 tensors | import: yes (converted) | — |
| attention variants / indexer | full causal GQA only | new ISA instruction(s) (e.g. a sparse-attention `VATT` variant with an index-selection step) and kernels |
| KV | paged F32 / INT8 | compressed / latent KV if the model uses MLA-like attention |
| tokenizer | external | the model's tokenizer files |
| multimodal | no | encoder programs (vision tower) — new VOID LANG programs |
| size | OLMoE 7B streams from a 27.7 GB file on 15 GB RAM | a very large MoE needs the external-SSD path (docs/10C) and real storage bandwidth; 5 TB physical test BLOCKED |
Acceptance test to run once the checkpoint exists: convert → layer-wise comparison with the reference implementation
(≤ 1e-4 relative per layer in FP32/BF16, identical expert choices) → perplexity on held-out text → VOID LANG program
bit-exact vs the engine → streaming under a memory limit.
