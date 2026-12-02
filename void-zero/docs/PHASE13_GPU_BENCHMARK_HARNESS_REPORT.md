# PHASE 13 — NVIDIA Benchmark Harness Hardening

## 1. Changes to `tools/vz_nvidia_bench.py`
| Required check | Implementation | Tested |
|---|---|---|
| NVIDIA GPU available | `nvidia-smi -L` must list a GPU | ✔ (absent / broken / fake GPU) |
| Driver functional | `nvidia-smi --query-gpu` answers; driver, memory, power limit recorded | ✔ (broken driver fixture) |
| CUDA available | `libcuda.so.1` loads and `cuInit(0) == 0` | ✔ (fails here: no libcuda) |
| llama.cpp built with CUDA | `llama_cpp.llama_supports_gpu_offload()` — **False on this machine's build** | ✔ |
| Layers really on the GPU | GPU memory used must grow by ≥ 70% of the GGUF size after loading with `n_gpu_layers=-1`; otherwise the model is BLOCKED and **no number is reported** | logic covered; needs a GPU to execute |
| GPU memory / utilisation / power | 100 ms sampler: `power.draw, utilization.gpu, memory.used`; energy = ∫ power | needs a GPU |
| Model files | GGUF existence + sha256 | ✔ |
| Tokenizer compatibility | GGUF tokenizer vs the HF tokenizer of the shared token files on a fixed probe text; mismatch ⇒ BLOCKED | ✔ (OLMoE GGUF = OLMoE HF; vs Qwen tokenizer refused) |
| Precision disclosure | per model: GGUF type vs VOID ZERO format, with perplexity | ✔ |
| Cold/warm, prefill, decode, TTFT, ppl, raw samples, median/stdev/min/max | in `measure()` / `stats()` | needs a GPU |

Model support: OLMoE (GGUF present, tokenizer verified); OLMo and Qwen **BLOCKED per model** (no GGUF files here).

## 2. Result on this machine
`results/phase13/this_machine.json`: `status: BLOCKED — gpu_present: nvidia-smi not found`. All three models BLOCKED.
OLMoE GGUF sha256 `dd99f244…5e048`; tokenizer match = true.

## 3. Status
| Comparison | Status |
|---|---|
| NVIDIA GPU measurements | **BLOCKED** (no NVIDIA hardware) |
| GPU vs VOID hardware | **BLOCKED** (no VOID hardware) |
| Tests | `tests/test_nvidia_harness.py` 5/5 PASS (synthetic fixtures; never a substitute for real GPU runs) |
