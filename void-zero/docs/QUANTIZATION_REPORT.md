# VOID ZERO — Quantisation Report (Phase 17: activation-aware 4-bit)

Model: OLMoE-1B-7B-0924. Machine: 4 vCPU Xeon (AVX-512 VNNI), 15 GB. **All numbers MEASURED** on this CPU.
Raw data: `results/phase17/awq_eval.json`, `results/phase17/awq_speed_interleaved.json`, build logs
`results/phase17/build_q4aw.log`, `build_q8.log`; statistics `results/phase17/awq_stats_olmoe.npz`.

## 1. Method
**Format unchanged.** `q4aw` uses exactly the Q4G64 storage of `q4` (4-bit codes, f16 scale + f16 min per 64
weights; same file size, same kernels, Exact Mode unaffected). Only the choice of scale/min per group changes:
```
plain Q4G64 : minimise  Σ_k (w_k − ŵ_k)²
q4aw        : minimise  Σ_k E[x_k²]^α (w_k − ŵ_k)²        (diagonal approximation of E[(x·(w − ŵ))²])
```
solved per group by weighted alternating least squares from 7 shrunk min/max starts (`tools/vz_import.py`
`quant_q4_aw`, `_q4_fit_w`). `E[x_k²]` = mean square of input column k of **that matrix**, measured by running the model:
| Matrices | Input statistics |
|---|---|
| wq, wk, wv | attention-norm output of the layer |
| **wo** | attention context before `wo` (new engine dump point `attn_ctx`) |
| **expert e: w_gate, w_up** | rows routed to expert e (`exp_x`), blended with the layer's FFN input when e saw few rows (shrinkage n/(n+32)) |
| **expert e: w_down** | expert e's `silu(gate)·up` (`exp_h`), blended with the layer mean |
| lm_head (Q8 here, statistics available) | final norm output |
Calibration: `tools/vz_calib_awq.py`, 2048 tokens (4 × 512 from `olmoe_{en_wiki,code,ar_wiki,chat}_calib.npy`,
128-token windows, expert-parallel off so that every expert's inputs pass through the dump points): 2097 statistics,
expert rows per (layer, expert) min 4 / median 210 / max 1258. **3136 of 3136 Q4 matrices** used statistics.
α = 1 everywhere except expert/dense `w_down` (α = 0.5): with α = 1, `w_down` output error got *worse* (+0.2…+1.7%) on
layer-3 held-out activations, α = 0.5 improved it (−0.2…−0.6%); `wq` −20.9%, `wo` −6.8%, expert gate −2…−4% (matrix-level,
layer 3).

## 2. Data hygiene (disclosed)
* Calibration files (`*_calib.npy`) share no 16-token sequence with any evaluation file (checked).
* **`olmoe_ppl1024.npy` is the same token sequence as `olmoe_en_wiki_eval.npy`**, and the α choice (one binary decision
  for `w_down`) used matrix-level errors on `olmoe_en_wiki_eval` / `olmoe_code_eval` tokens. These two files are
  therefore reported separately; the **independent held-out** sets are `ar_wiki_eval`, `chat_eval`, `long_eval`.

## 3. Quality (8 windows × 128 tokens per file, fresh context per window)
Reference: the same model with **every** matrix in Q8G64 (rel. RMS weight error 0.6%) — the closest-to-BF16 model this
machine runs in RAM.

| Perplexity | Q8 reference | Q4G64 (`q4`) | **Q4G64-AW (`q4aw`)** | llama.cpp q4_0 (official GGUF) |
|---|---|---|---|---|
| ar_wiki_eval (held out) | 6.247 | 6.911 (+10.6%) | **6.469 (+3.6%)** | 6.708 (+7.4%) |
| chat_eval (held out) | 7.120 | 7.559 (+6.2%) | **7.212 (+1.3%)** | 7.563 (+6.2%) |
| long_eval (held out, first 1024) | 18.951 | 19.924 (+5.1%) | **19.454 (+2.7%)** | 20.570 (+8.5%) |
| en_wiki_eval = ppl1024 (used for α) | 18.046 | 19.830 (+9.9%) | 18.307 (+1.4%) | 19.135 (+6.0%) |
| code_eval (used for α) | 6.173 | 6.498 (+5.3%) | 6.351 (+2.9%) | 6.492 (+5.2%) |

| vs Q8 reference (ppl1024 windows, 256 positions) | `q4` | **`q4aw`** | GGUF q4_0 |
|---|---|---|---|
| logits relative L2, mean / max | 0.119 / 1.20 | **0.080 / 0.37** | 0.114 / 0.97 |
| top-1 agreement | 86.7% | **90.6%** | 87.9% |
| mean KL(Q8 ‖ model) | 0.221 | **0.032** | 0.198 |
| greedy tokens identical to Q8 (of 64, after `olmoe_prompt64`) | 64 | 64 | 6 |
The GGUF row runs a different engine (llama.cpp kernels, different arithmetic), so its greedy divergence after 6 tokens
mixes quantisation and kernel differences; its logits/KL are still comparable.

**Result:** activation-aware selection removes most of the 4-bit loss: on the three independent sets the gap to Q8
shrinks from +5.1…+10.6% to **+1.3…+3.6%** (2–5× smaller), KL to the reference drops 7×, and Q4G64-AW is better than
llama.cpp q4_0 on every file — at the same bits per weight as before.

## 4. Size and speed
| | Q8 | q4 | q4aw | GGUF q4_0 |
|---|---|---|---|---|
| file | 7360 MB | 4005 MB | 4005 MB | 3928 MB |
| prefill tok/s (64-token prompt, median of 5) | 56.4 | 57.8 | 67.4 | 82.2 |
| decode tok/s (median of 5) | 17.9 | 24.3 | 26.1 | 23.4 |

**Corrected claim (kept visible):** in that sequential run `q4aw` prefill looked "distinct" (+17%) from `q4`. The two
files use the same format and kernels, so an interleaved re-measurement was made (3 processes each, alternating order,
1 warm-up + 5 runs each, `awq_speed_interleaved.json`): prefill 65.5 vs 64.0 tok/s, decode 27.1 vs 26.3 —
**within noise**. The first difference was a run-order effect. q4aw has **no** speed advantage or cost.
llama.cpp is faster at prefill on this CPU (VOID's AMX path, opt-in, closes part of that: docs/PHASE16); decode is similar.

## 5. Tests
`tests/test_quant_awq.py` (5): same blob size; lower output error than plain Q4 on held-out synthetic activations with
outlier channels; uniform importance ≈ plain; the engine kernel reads the AWQ blob unchanged; statistics mapping for
every role (wq/wk/wv/wo/expert gate/up/down/lm_head) and α per role.

## 6. Limits and next steps
* Diagonal approximation (no cross-column correlations); GPTQ-style error feedback could reduce the remaining gap.
* Calibration is 2048 tokens of 4 domains; experts with few routed rows fall back towards the layer statistics.
* Measured on OLMoE only; OLMo / Qwen not re-quantised in this phase.
* Reproduce:
```
python3 tools/vz_calib_awq.py --vzm /home/user/models/vzm/olmoe-1b-7b-q4.vzm --out results/phase17/awq_stats_olmoe.npz
python3 tools/vz_import.py /home/user/models/OLMoE-1B-7B /home/user/models/vzm/olmoe-1b-7b-q4aw.vzm --wtype q4 --override tok_embd=q8 --override lm_head=q8 --awq-stats results/phase17/awq_stats_olmoe.npz
python3 tools/vz_import.py /home/user/models/OLMoE-1B-7B /home/user/models/vzm/olmoe-1b-7b-q8.vzm --wtype q8
python3 tools/vz_phase17_awq_eval.py --out results/phase17/awq_eval.json
```
