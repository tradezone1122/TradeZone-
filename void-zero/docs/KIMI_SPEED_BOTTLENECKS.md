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

Whole model, 93 layers, real weights, the reference prompt, 3 greedy steps; every dense matrix except the router,
`kv_b_proj` and conv kernels as Q8G64 + outlier split (keep 8), calibrated on the prompt forward
(`results/kimi_k31/gen_paris_q8pack.json`, `.log`, `.step{0,1,2}.logits.npy`; CPU):

| | BF16 reference | Q8G64 + split |
|---|---|---|
| generated tokens | " Paris" "." " Paris" | **" Paris" "." " Paris" (identical)** |
| top-10 overlap per step | — | 10 / 9 / 10 |
| max \|Δ logit\| on shared top-10 (mean) | — | 0.098 (0.052) / 0.083 (0.037) / 0.243 (0.098) |
| top-1 margin per step | 1.391 / 0.833 / 0.323 | 1.464 / 0.815 / 0.277 |
| routed-expert overlap with BF16 routes (prefill / dec 1 / dec 2) | — | 98.2 % / 98.4 % / 93.8 % |
| dense weight bytes executed, 3 forwards | 329.0 GB BF16 | **174.9 GB (53.2 %)** → 58.3 GB per forward |
| dense kernel time, 3 forwards | numpy BF16 (inside compute_s) | 36.3 s VOID `vz_matmul` |
| on-the-fly quantisation, 3 forwards | — | 981 s (one-time on the target: PackStore) |
| step time (s) | 2,575 / 947 / 849 | 1,824 / 843 / 844 |
| expert fetch per decode token (s) | 462 / 364 | 454 / 455 (unchanged: B2) |
| expert compute (s) prefill / dec / dec | 226 / 47 / 47 | 40 / 10 / 10 (not explained yet; same MX kernel) |
| network bytes | 497.6 GB | 497.5 GB (BF16 still streamed: no disk here for the store) |
| peak RSS | 7.0 GB | 10.8 GB (BF16 + packed copy both alive while packing) |

Reading:
* **Accuracy:** Q8G64 + outlier split keeps the greedy output and the top-10 of every step; the routed-expert sets
  drift by 2–6 % (the router itself stays BF16, its input changes slightly). This is the evidence for using Q8 for the
  dense weights; it is one prompt, 3 tokens — a longer quality benchmark (perplexity on a fixed text) is still to do.
* **Bytes (the B1 lever):** dense bytes per forward 109.2 → **58.3 GB** (−47 %); per decode token 135 → ≈ 84 GB
  (ARCH, from the measured byte counts). On this machine the BF16 still came over the network, so the step time only
  shows the compute side: the dense matmuls went from numpy BF16 (≈ 400 s per decode token, inside compute_s) to
  ≈ 12 s of VOID kernel, but the on-the-fly quantisation (≈ 327 s per forward) took most of that gain back. The
  PackStore (below) removes both the quantisation and the BF16 read.
* **Not yet a speed claim:** no step was run with the packed weights coming from an SSD; the 58.3 GB figure is a byte
  count, the time per token on the laptop depends on its measured SSD bandwidth.

### PackStore (one-time packed copy on the SSD)

`tools/vz_kimi_pack.py PackStore`: one file per tensor (header, outlier columns + their exact BF16 copy, 4096-aligned
blob in the VZM layout), written to `.part`, fsync'd, renamed; SHA-256 per file; `verify_all()` after a copy or a
reboot; a missing checksum means "not trusted". `KimiPacked(store=…)` reads stored tensors in the prefetch thread and
does not fetch their BF16 originals. Tests: `tests/test_kimi_pack.py` (8 OK: bit-identical round trip in preload and
mmap modes, flipped byte, truncated file, interrupted write). Real-weight check (`tools/vz_kimi_store_check.py`):
`results/kimi_k31/pack_store_check.json` — layer 0 (dense MLP layer), real prompt, CPU, store on this container's
disk (NOT the external SSD):

| | pass 1: BF16 from network, pack, write | pass 2: read from the store |
|---|---|---|
| network bytes | 2.341 GB | 0.8 MB (embedding rows only) |
| packed bytes read | — | 1.244 GB in 3.84 s (0.32 GB/s, this container's disk) |
| quantisation | 6.5 s | 0 |
| layer compute | 11.7 s | 0.18 s |
| layer total | 22.6 s | 4.7 s |
| hidden state | — | **bit-identical to pass 1** |
| files / SHA-256 | 11 written | 11 / 11 verified |
