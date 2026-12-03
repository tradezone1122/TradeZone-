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
⟨S7_RESULTS⟩
