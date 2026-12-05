# VOID ZERO — Kimi K3.1 speed: measured bottlenecks and work in progress

Labels: **CPU** = measured on this container (4 cores, 16 GB, weights streamed from the hub over the network at
117–135 MB/s); **ARCH** = arithmetic from measured byte counts (no time measured). Nothing here was measured on the
target laptop (24 GB RAM, external 5 TB SSD); no SSD bandwidth, tokens/s or energy figure for that machine is claimed.

## 1. Where the time goes today (real run, `results/kimi_k31/gen_paris.json`)

Whole model, real weights, prompt "The capital of France is" → " Paris" "." " Paris" (CPU):

| Step | Time | Dense weights read | Experts read | Expert fetch (blocking) | Network |
|---|---|---|---|---|---|
| prefill (6 tokens) | 2,574 s | 109.2 GB | 111.4 GB (6,346 experts) | 1,285 s | 222.9 GB at 117 MB/s |
| decode 1 | 947 s | 109.2 GB | 25.8 GB (1,472 experts) | 462 s | |
| decode 2 | 849 s | 109.2 GB | 25.8 GB (1,472 experts) | 364 s | |

Totals: 497.6 GB streamed, 3,691 s of 4,370 s spent in the network reads; peak RSS 7.0 GB.

Per decode token the model reads **≈ 135 GB**: 111.5 GB of dense BF16 weights (attention 72.8 GB, shared experts 24.3 GB,
router + latent projections 10.6 GB, LM head 2.35 GB — `results/kimi_k31/model_inventory.json`) and 25.8 GB of routed
experts (16 per layer, MXFP4). Nothing is kept between tokens.

## 2. The three largest bottlenecks (ranked by measured share)

| # | Bottleneck | Measured evidence | Consequence on the target (ARCH) |
|---|---|---|---|
| **B1** | **Dense BF16 weights re-read every token: 111.5 GB of 135 GB (82 %)** | inventory + trace `dense_bytes` 109.2 GB per forward | at an SSD read rate of B GB/s the floor is 135 / B s per token (B = 2 → 68 s) even with perfect overlap; 24 GB RAM cannot cache 111.5 GB |
| **B2** | **Experts fetched synchronously after routing, no cache** | `expert_fetch_s` 364–462 s of 849–947 s per decode token; 55.6 % / 62.7 % of each decode token's experts had already been used by earlier tokens of the same layer (real routes) | expert I/O is not hidden behind compute and is repeated |
| **B3** | **CPU compute path** | numpy BF16 matvec 1.0 GB/s of weights (12288 × 7168, T = 1 and 6); VOID `vz_matmul` 0.5 ms per 4096 × 7168 matrix at T = 1 (Q8 / Q4 / MXFP4); experts repacked in Python per use | ≈ 110 s per token of dense compute in numpy alone; T = 6 kernel path 8–10× slower per token than T = 1 (prefill) |

## 3. B1 — dense weights as VOID Q8G64 / Q4G64 with outlier split (in progress)

* C quantiser `vz_quant_bf16` (src/vz_kimi.c): BF16 → Q8G64 (8.5 bit) / Q4G64 (4.5 bit), the VZM layouts already read by
  `vz_matmul` and by the engine QMV unit (no format change). Q8 bytes identical to `tools/vz_import.py quant_q8`; Q4
  error ≤ 1.02 × the reference numpy fitter. Speed (CPU, 4 threads): Q8 0.49 GB/s, Q4 0.13 GB/s of BF16 → a one-time
  pack of 111.5 GB takes ≈ 4 min (Q8) / 14 min (Q4) of CPU on this machine.
* **Real-weight study** (`tools/vz_kimi_pack_study.py`, layers 0–1, 24 matrices, real captured activations; output
  error vs float64 with the BF16 weights):
  * Q8: 0.14–0.92 % on attention / MLP; **5.2–6.2 % on the MoE-input matrices** (latent down, shared gate / up).
  * Q4: 1.8–6.4 % on attention / MLP; **23–28 %** on the MoE-input matrices; router top-16 changed in 6 of 8 tokens.
  * Cause found: the MoE input has a **massive activation channel** (6645, 60–78 × the row RMS in every token; also
    4970, 6237). Its weight column's quantisation error is multiplied by that activation.
  * **Outlier split** (`Packed(keep_cols=…)`): the calibrated outlier input channels stay exact (fp32 copy of the BF16
    columns, ≤ 8 per matrix, 0.06 % extra bytes); the packed part is quantised and fed with them zeroed. Calibrated on
    tokens 0–3, evaluated on tokens 4–7 (`results/kimi_k31/pack_study_keep8.json`): MoE-input matrices Q8 5.2–5.8 % →
    **0.9–1.0 %**, Q4 23–26 % → 7.6–8.6 %; router Q8 0.33 % → 0.06 %. Q8 + split ≤ 1.25 % on every matrix.
  * Packed compute: 0.57 s for the 24 matrices vs 4.14 s numpy BF16 (7.3 ×, CPU, T = 8).
* Two-layer check (real prompt, layers 0–1): hidden state vs BF16 3.2 % (Q8 + split), 9.6 % (Q4 + split) → Q8 is the
  candidate; Q4 is not used for dense weights unless an end-to-end run shows it is acceptable.
* Kept BF16 (exactness / direct use): the router (`gate.weight`), MLA `kv_b_proj` (used directly by the absorbed
  attention), conv kernels, all vectors.
* **End-to-end acceptance** (whole model, 93 layers, the reference prompt, 3 greedy steps, compared with the BF16 run):
  see §5.

## 4. Next (B2, B3)

* B2: expert cache in RAM under the 24 GB budget (LRU per layer, sized from the measured reuse), expert fetch started
  as soon as routing is known and overlapped with the shared-expert / dense compute of the same layer; the existing
  VOID runtime (`src/vz_llm.c`) already has an O_DIRECT streaming ring, an expert LRU cache and a memory limit — the
  Kimi path will reuse them instead of a second implementation.
* B3: all dense and expert matmuls through `vz_matmul` on packed tensors (no numpy BF16, no per-use Python repack); fix
  the T > 1 kernel path for prefill.

## 5. End-to-end result of B1

(filled in when the whole-model run `results/kimi_k31/gen_paris_q8pack.json` ends)
