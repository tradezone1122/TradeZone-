# VOID ZERO — Model Compatibility

## States
| state | rule |
|---|---|
| SUPPORTED | adapter exists, every tensor present with the right shape, every required operator implemented, tokenizer usable, f32 fits the RAM budget |
| SUPPORTED_WITH_ADAPTATION | as above but needs Q8 / Q4 weights or stream mode to fit (adaptation listed) |
| PARTIALLY_SUPPORTED | runs only through another VOID path (Kimi K2 / K3 / Linear → `tools/vz_kimi_real.py`) or lacks a tokenizer |
| UNSUPPORTED | unknown model_type, unimplemented operator (e.g. `rope_scaling:yarn`, sliding window, logit soft-capping), pre-quantised weights (GPTQ / AWQ / FP8 / int), pickle-only, GGUF |
| INVALID_MODEL_DIRECTORY | no config / weights, corrupt header, missing shard, shapes not matching the config, tokenizer larger than the vocabulary |

## Architectures and formats
| supported (orchestrated, validated) | other VOID path | unsupported |
|---|---|---|
| Qwen2 (dense, QKV bias, tied head) | Kimi K3.1 (CPU executor, streamed) | Llama 3 with rope scaling, Mistral sliding window, Gemma soft-capping, Mamba / RWKV, Mixtral, DeepSeek, any custom-code model |
| OLMo (non-parametric LayerNorm, clip_qkv) | | |
| OLMoE (MoE softmax top-k, qk-norm) | | |
| source dtypes F32 / F16 / BF16 safetensors | | pickle, GGUF, pre-quantised tensors |

Engine operators (named so a missing one is reported): embedding, rmsnorm, layernorm_no_affine, rope, gqa_attention,
causal_mask, qkv_bias, qk_norm, clip_qkv, swiglu_mlp, silu, moe_softmax_topk, moe_norm_topk, lm_head, tied_lm_head.

## Numerical validation (preparation gate)
Every position of 4 prompts (48 positions for the real models), PyTorch fp32 eager, local files, no remote code.

| model / weights | quality vs fp32: top-1 (gate) | engine vs same-weights + int8-act emulation: top-1 / rel-L2 | READY |
|---|---|---|---|
| tiny Qwen2, f32 | 1.000 (1.0) | 1.000 / 2.6e-7 (gate ≤ 1e-4) | yes |
| Qwen2.5-0.5B, Q8 | 0.979 (0.95) | 0.979 / 0.045 | yes |
| Qwen2.5-0.5B, Q4 | 0.812 (0.80) | 0.958 / 0.044 | yes (just above the gate) |
| OLMo-1B, Q4-mix | 0.917 (0.80) | 1.000 / 0.018 | yes |
| altered weights (mutation) | — | — | **refused** (validation) |
| tampered bytes (mutation) | — | — | **refused** (checksum) |

Note: Qwen Q4 has one position with cosine 0.10 vs fp32. PyTorch shows the same loss on the same Q4 weights, so the
loss comes from quantisation, not the engine. The gate is top-1 only.
