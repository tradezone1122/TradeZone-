# VOID Model Training Plan

## 1. Audit result

There is **no training code** in this repository: no backward pass, no optimizer, no dataset pipeline, no
checkpoint writer for trained weights. What exists and is reusable: model readers (HF safetensors → VZM converters),
tokenizers, the evaluation tool `tools/vz_eval.py` (perplexity, logits vs PyTorch), calibration data handling for
quantisation (`/home/user/models/calib`). Status of training: **PLANNED**.

## 2. Pipeline to build (in order)

1. **Evaluation set first** (from real repositories, no invented answers): tasks taken from git history — the commit
   message is the task, the diff is a reference, the tests at that commit are the judge. Metrics: tests pass, build
   passes, diff touches the right files (checked with `vz_ai` deps).
2. **Data**: this repository + permissively licensed repositories (licence checked per repository, recorded), each
   example = (retrieved context from VOID Memory, task, accepted change). No private data, no user email or names.
3. **LoRA fine-tuning** of a small open-weight model (0.5 B first) with PyTorch on CPU (torch is installed; CPU only,
   no CUDA). Adapters stored separately from the base weights; base weights never changed.
4. **Gate**: keep an adapter only if the evaluation set improves and no regression fails (`VOID_AI_MODEL_ROADMAP.md` §4).
5. **Run** the tuned model through VOID (merge adapter → VZM → `vz_llm`), bit-exact check against PyTorch.

## 3. Compute estimate (ARCH, from a CPU measurement — not a training run)

Measured here: fp32 GEMM 329 GFLOP/s on 4 vCPU (CPU, torch 2048³). Training cost ≈ 6 × parameters × tokens FLOP
(upper bound; LoRA saves the weight-gradient part).

| Job | FLOP | Time at 100 % of the measured rate |
|---|---:|---:|
| 0.5 B model, 10 M tokens | 3.0e16 | ≈ 25 h |
| 7 B model, 10 M tokens | 4.2e17 | ≈ 15 days |

Real efficiency is lower than 100 %, so these are floors. Conclusion: 0.5 B LoRA is feasible on CPU; 7 B and larger
need a machine with far more compute. With NVIDIA / CUDA excluded by rule, options are a many-core CPU server, a
non-NVIDIA accelerator, or VOID engines later — the owner's decision (not made here).

## 4. Not claimed

No model has been trained or fine-tuned. Storing facts in project memory is not learning in the weights.
