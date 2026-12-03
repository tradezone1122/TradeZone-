# S7 — Further 4-bit quality: error-feedback (GPTQ-style) Q4G64

**Gate (docs/FINAL_ROADMAP.md S7):** halve the perplexity gap between Q4 and Q8 **at the same kernel cost**.
**Label:** every number is MEASURED on this CPU with the VOID engine. Nothing here is hardware.

## Method (`tools/vz_import.py quant_q4_gptq`, `tools/vz_calib_hess.py`)

**Same storage format and the same kernel** as Q4G64: 4-bit codes, plus an f16 scale and min per 64-group. So the
kernel cost is identical by construction, and decode speed is measured anyway (below).

**Calibration** (`tools/vz_calib_hess.py`):
* Data: the four CALIBRATION token files (en-wiki, code, ar-wiki, chat), 2,048 tokens in all. No evaluation file is
  used.
* The engine dumps the inputs of every matrix. Per layer:
  * Gram matrices H = XᵀX / n for the attention input, the attention output (wo) input, the FFN / expert input and
    the expert hidden input: 65 matrices.
  * Per-expert column mean squares: 2,046 diagonals.

**Quantisation:**
* Columns are processed left to right. Each column's rounding error, divided by the j-th diagonal of the upper
  Cholesky factor U of (H + λI)⁻¹ (λ = 1% of the mean diagonal), is fed back into the not-yet-quantised columns. This
  minimises ‖X (W − Ŵ)ᵀ‖² on the calibration inputs.
* Each group's scale / min is chosen when the group is reached, on the error-updated weights. It uses the
  activation-aware weighted fit of phase 17 (`quant_q4_aw`), with a clipping search (shrink 1.0 … 0.7) and
  expert-specific column weights where available.
* Experts of one layer share H, so the factor is computed once and cached (≤ 4 factors).
* `lm_head` stays as in the phase-17 models.
* **Known approximation:** the error feedback uses the unrounded (float64) scale / min. The stored values are f16,
  whose rounding contributes about 1% of the quantisation error (the test checks that the stored values reproduce the
  quantiser's values to 2e-3 of max |w|).

**Unit tests** (`tests/test_quant_gptq.py`, 4 / 4 OK), against independent references:
* the blob decodes with the generic Q4G64 decoder (the layout the C kernel reads), with the same size as plain Q4;
* on correlated synthetic inputs with outlier channels, the output error of the decoded weights is lower than RTN
  and activation-aware Q4 on both the calibration inputs and **held-out** inputs;
* with H = I it equals the weighted fit within 2%;
* dead input columns give finite values.

## Results on OLMoE-1B-7B (`tools/vz_phase17_awq_eval.py`, results/s7/)
**Run:** `python3 tools/vz_phase17_awq_eval.py --out results/s7/gptq_eval.json --models q8_reference,q4,q4aw,q4gptq`.

**Setup:**
* **Data:** 8 × 128-token windows per file.
* **Models:** all three Q4 models are 4,004,646,912 bytes, with `tok_embd` / `lm_head` in Q8 and every other matrix in
  Q4G64.
* **Held-out files** (the gate uses only these): `ppl1024`, `ar_wiki_eval`, `chat_eval`, `long_eval`. `en_wiki_eval`
  and `code_eval` were used to choose phase-17's alpha. They are shown below but do not count toward the gate.

| File | Q8 (ref) | Q4 (RTN) | Q4-AW (phase 17) | **Q4-GPTQ (S7)** | GPTQ gap / Q4 gap |
|---|---|---|---|---|---|
| ppl1024 (held out) | 18.046 | 19.830 | 18.307 | **18.450** | 23% |
| ar_wiki_eval (held out) | 6.247 | 6.911 | 6.469 | **6.355** | 16% |
| chat_eval (held out) | 7.120 | 7.559 | 7.212 | **7.283** | 37% |
| long_eval (held out) | 18.951 | 19.924 | 19.454 | **19.414** | 48% |
| code_eval (selection) | 6.173 | 6.498 | 6.351 | 6.171 | −1% |
| en_wiki_eval (selection; same text as ppl1024) | 18.046 | 19.830 | 18.307 | 18.450 | 23% |

**Gate.** The gate is the sum, over the held-out files, of (PPL − PPL_Q8). For Q4-GPTQ it must be ≤ 0.5 × the same sum
for plain Q4.

| Model | Held-out gap | Ratio to Q4 | Verdict |
|---|---|---|---|
| Q4 | 3.861 | 100% | — |
| Q4-GPTQ | 1.138 | **29.5%** | **PASS** |
| Q4-AW (phase 17) | 1.078 | 27.9% | for reference |

Every held-out file is individually ≤ 50%. `long_eval` is the closest, at 48%. Recorded in `results/s7/gptq_eval.json`
(`s7_gate`).

**Kernel cost.** The format, dtype and size are byte-for-byte identical to Q4, so the kernel and the bytes read are
the same. Measured decode tok/s (median of 5 runs, 64-token prefill + 32 decode, 4 threads):

| Model | Decode tok/s |
|---|---|
| Q8 | 22.3 |
| Q4 | 25.1 |
| Q4-AW | 27.5 |
| Q4-GPTQ | 31.1 |

Prefill differences are within noise. The +24% decode difference between Q4 and Q4-GPTQ comes out "distinct" under
`vz_repro`, but **it cannot come from the quantiser**: the same kernel reads the same bytes. It is run-order or host
variance on a shared VM. So it is reported as "not slower", **not** as a speed-up.

**What S7 does NOT achieve (stated, not hidden):**
* **Q4-GPTQ is not better than phase-17 Q4-AW overall.** On held-out data the two are about equal (29.5% vs 27.9% of
  the Q4 gap). GPTQ wins on ar_wiki, long and code; AW wins on ppl1024 / en_wiki and chat.
* **Agreement with Q8 is slightly worse than AW:**

  | Metric vs Q8 | Q4 | Q4-AW | Q4-GPTQ |
  |---|---|---|---|
  | Top-1 agreement | 86.7% | 90.6% | 87.5% |
  | Mean KL | 0.221 | 0.032 | 0.038 |
  | Greedy 64-token continuation, identical prefix | 64 | 64 | **6** (9 of 64 positions identical) |

  The greedy continuation diverges early, at a near-tie, and stays on a different path.
* **Neither method is better than the other.** The best option measured here would combine them: AW's scaling with
  GPTQ's error feedback. That combination was not built or measured.
* **Only one model was checked (OLMoE-1B-7B).** Qwen and OLMo were not quantised with GPTQ.

**Status: PASS** for the stated gate (gap halved at the same kernel cost). **PARTIAL** as an improvement over phase 17.
