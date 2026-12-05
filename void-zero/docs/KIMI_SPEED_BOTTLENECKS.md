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

## 4. B2 — experts: measured before building (cache and early fetch)

**Cache** (`tools/vz_kimi_expert_cache_sim.py` → `results/kimi_k31/expert_cache_sim.json`; ARCH: replay of the real
routes of the whole-model run, hit rate only):

| policy | 4 GB | 8 GB | 12 GB | 16 GB | unbounded |
|---|---|---|---|---|---|
| global LRU, decode 1 / decode 2 | 0 / 0 % | 0 / 0 % | 0 / 0 % | 0 / 0 % | 55.6 / 62.7 % |
| per-layer LRU (budget / 92) | 0 / 0 % | 0 / 0 % | 0 / 0 % | 0 / 0.07 % | |
| layer-pinned (whole layers, latest token's 16) | 0.2 / 2.5 % | 0.3 / 5.6 % | 0.6 / 10.1 % | 1.1 / 15.0 % | |

Every token sweeps 92 layers × 16 experts = 25.8 GB, more than the budget, so an LRU evicts each expert before its
layer comes back (0 % hits). Token-to-token reuse in the same layer is 38.6 % (568 / 1,472); a cache can only keep
it for the layers it pins. Within the 24 GB laptop (dense Q8 streamed, ≈ 12–16 GB free for experts) the measured
policy saves **10–15 % of expert bytes** (≈ 2.6–3.9 GB per token of 25.8). Only 3 positions exist: a long
generation is needed to confirm.

**Early fetch** (`tools/vz_kimi_route_predict.py` → `results/kimi_k31/route_predict.json`; CPU, real weights and
activations, layers 2–15, the 6 prompt tokens; the next layer's REAL router applied to an earlier activation;
recall of the true top-16):

| predicted from | lead time | top-16 | top-24 | top-32 | top-48 (3 × bytes) |
|---|---|---|---|---|---|
| attention input of layer l+1 | one attention block | 48.7 % | 58.6 % | 65.3 % | 73.6 % |
| FFN input of layer l | about one layer | 45.8 % | 53.1 % | 59.1 % | 64.2 % |
| own FFN input (sanity check) | 0 | 100 % | | | |

(layer 13 from layer 12's FFN input: 4 % — an outlier, kept in the per-layer table.)

**Decision (measured, not assumed):** the decode is I/O-bound (bytes / bandwidth); compute after B1 is ≈ 22 s per
token on this CPU (dense kernel ≈ 12 s + experts ≈ 10 s) against 84 GB of reads. A speculative fetch of 16 experts
wastes ≈ 52 % of what it reads; widening to 48 buys 64–74 % recall for 3 × the expert bytes. In a bandwidth-bound
system that adds time. So: **no speculative expert prefetch**; the expert fetch is issued as soon as routing is
known and the I/O queue is kept full (dense of the next layer already streams in the background); the cache is the
layer-pinned policy, worth 10–15 % of expert bytes. The large lever stays bytes: dense (58.3 GB after Q8) is still
69 % of a token's 84 GB.

## 4b. Next

* B1 phase 2: per-tensor precision by measured sensitivity (Q4 where the output error stays low, e.g. some attention
  projections at 1.5–2 %), validated end to end like Q8.
* B2: layer-pinned expert cache in the Kimi path (10–15 % of expert bytes), confirmed on a longer generation.
* B3: the T > 1 kernel path (prefill), expert MXFP4 tensors built from stored blobs without per-use copies; the
  unexplained expert-compute drop (47 → 10 s per decode token) to be isolated.
* Laptop: the PackStore of all 93 layers (≈ 58 GB) on the 5 TB SSD; measure its real read bandwidth and the
  per-token time (H-SSD / H-KIMI).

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

## 6. Phase V — measure every stage, then fix the largest (3X directive)

### 6.1 Per-operation cost (measured)

`tools/vz_kimi_profile.py` → `results/kimi_k31/profile_ops.json` (CPU, real weights over the network, layers 0–3 =
KDA + dense MLP, 2 × KDA + MoE, MLA/DSA + MoE; prefill of 6 tokens + 2 teacher-forced decode tokens):

| decode token, layers 0–3 | s | share |
|---|---|---|
| on-the-fly quantisation (one-time with PackStore) | 18.2–19.6 | 43 % |
| expert fetch, blocking (network) | 13.0–13.1 | 30 % |
| dense weight wait (prefetch not hidden) | 9.3–10.3 | 22 % |
| everything computed (dense kernel, experts, KDA, MLA, DSA, routing, SiTU, AttnRes, KV) | ≈ 0.8 | 2 % |

Disk (`tools/vz_storage_bench.py` → `results/kimi_k31/storage_container_disk.json`, THIS container's virtio disk, not
a laptop SSD): sequential 4 MiB O_DIRECT 1.43 GB/s, expert-sized blocks at QD 8 1.99 GB/s, sustained 1.62–1.68
GB/s, 4 KiB QD 1 21.9 k IOPS (p99 0.12 ms).

**Decode cost model** (`tools/vz_kimi_cost_model.py` → `results/kimi_k31/cost_model_decode.json`; ARCH from the
measured inputs above): 83.9 GB per decode token (dense Q8 58.0 + experts 25.8); reads 42–59 s at the container
disk's rates; CPU compute 28.5 s, of which **expert tensor build 9.5 s** (pure copies), router / kv_b BF16 numpy
2.7 s, expert MXFP4 matmul 2.5 s, dense projections ≈ 10 s, KDA delta rule 0.9 s, MLA 0.5 s; serial 71–87 s,
perfectly overlapped 42–59 s.

**Three largest bottlenecks now:** (1) bytes per token (83.9 GB); (2) I/O and compute serialised (expert fetch
blocks after routing; 29 s lost vs overlap); (3) CPU copies (9.5 s of 28.5 s).

### 6.2 Fix — expert tensors without copies (B3)

`tools/vz_kimi_real.py MX`: the VOID MXFP4 tensor descriptor points at the checkpoint's code and E8M0 arrays (the
same bytes `repack_mxfp4` concatenated). Bit-identical (`tests/test_kimi_real.py TestMXZeroCopy`); build per
expert-sized matrix 14.4 ms → 0.01 ms (CPU) → removes the 9.5 s per token.

### 6.3 Fix — dense residency planner under the RAM budget (R1)

Each dense tensor is used exactly once per token, so a byte kept in RAM saves one byte of reads per token, every
token (experts: 10–15 % hit rate measured, §4). `plan_residency()` pins whole tensor kinds across all layers first
(largest first), then fills layer by layer; `KimiPacked(resident_gb=…)` keeps those packed tensors after their first
use and never reads them again. Tests: `tests/test_kimi_pack.py` (planner never exceeds the budget, never plans the
router / kv_b / vectors; byte formula = `Packed.nbytes`).

Real-weight check (`tools/vz_kimi_resident_check.py` → `results/kimi_k31/resident_check.json`; CPU, layers 0–3,
budget 1.5 GiB = 1.61 GB of 3.02 GB packed):

| | no residency | 1.61 GB resident |
|---|---|---|
| hidden state (prefill, decode 1, decode 2) | | **bit-identical** |
| bytes read per decode token (network, BF16) | 6.58 GB | 3.55 GB (−46 %) |
| decode token wall | 45.8 / 45.0 s | 26.9 / 25.9 s (−42 %) |
| on-the-fly quantisation per decode token | 19.8 / 20.1 s | 6.5 / 6.1 s |

Whole model (`results/kimi_k31/resident_plan_full_model.json`; ARCH): packed dense 57.2 GB; a 14 GiB budget keeps
15.0 GB resident (26 %) → **83.9 → ≈ 68.9 GB per decode token (−18 %)**.

24 GB laptop RAM budget used for that figure (ARCH; to be confirmed by measured RSS on the laptop): OS + desktop
≈ 4 GB (assumed), Python + libraries 0.5 GB, double-buffered dense layer + in-flight experts ≤ 2.5 GB (prefill),
KDA / MLA state 0.5 GB, safety margin 2 GB → resident budget ≈ 14 GiB. Peak RSS measured here: 8.4 GB for the
4-layer check with on-the-fly packing.

### 6.4 Where the 3X target stands (stated, not claimed)

On a CPU laptop the decode is bound by bytes / storage bandwidth: ≈ 68.9 GB per token after R1. No tokens/s figure
for the laptop, no NVIDIA comparison and no 3X statement is made until the fixed benchmark runs on real hardware
with identical model, weights, precision, prompt, context and batch on both sides. The next levers, in measured
order of size: dense precision per tensor (Q4 where the error allows), overlapping the expert fetch with the
dense stream (bottleneck 2), and then the architecture study (near-data compute / expert locality) against these
measured byte counts.

## 7. S19 — non-blocking expert fetch (measured) and the external-projects phase

**Change** (`tools/vz_kimi_real.py` `ffn`): right after routing, the routed experts' weights are requested in chunks
(4 experts) on a dedicated 2-thread pool, separate from the dense next-layer prefetch thread. While they travel, the
compute thread runs the MoE latent projection and the shared expert; then each chunk is computed as it lands
(S19b: arrival order) and the weighted sum is done in the canonical expert order, so the result is bit-identical.

**Measured** (CPU, real weights over the network, layers 0–3, prefill + 2 teacher-forced decode tokens, 2 rounds
alternating A/B, `results/kimi_k31/async_expert_check.json`):

| phase | blocking wall / expert wait | S19 wall / expert wait |
|---|---|---|
| prefill | 70.1 / 46.1 s | 68.5 / 41.0 s |
| decode 1 | 37.4 / 13.0 s | 34.8 / 10.5 s |
| decode 2 | 35.6 / 12.7 s | 34.2 / 10.5 s |

Bit-identical in every run. The gain is modest because the fetch is bandwidth-bound and the compute it can hide behind
is ≈ 3 s on 3 MoE layers while the fetch takes 10–13 s; S19 removes blocking but cannot create bandwidth. The bytes per
token lever (multi-token verify, residency, Q4) is the larger one.

**Predictor study** (`results/kimi_k31/trace_predict.json`, real routes): previous-token, frequency, nearest-trace
(MoE-Infinity-style) and similarity-weighted predictors reach 22–32 % recall at 16 experts (≈ 190 MB wasted per
layer per token) — below the next-router predictor (46–49 %). Not adopted; draft-route prediction is next.

**Next (measured order):** cost-aware prefetch admission with wasted-byte accounting; prefill (T > 1) kernel path
(prerequisite for multi-token verify); drafter + verifier; per-tensor Q4 / Q8; S15 harness.

## 8. Second delivery — S²-MoE and StreamEP (analysed, re-implemented as ideas, measured)

Licences and per-file tables: `docs/research/EXTERNAL_PROJECTS_ANALYSIS.md` §6–§7. S²-MoE is MIT; the StreamEP
artifact arrived without its StreamInfer core code (only scripts/figures), so only its stated principle was used.
No code copied; no CUDA / NVSHMEM path brought into VOID.

**8.1 Expert-sparse self-draft (S²-MoE idea).** `tools/vz_kimi_real.py` gained `draft_experts=D`: the draft pass keeps
the top-D of Kimi's 16 routed experts (weights rescaled to the full sum) and records the full routes it saw
(routing capture), so the verify pass can prefetch them. Unit-tested (`tests/test_kimi_real.py`).
Bytes model on VOID measurements (ARCH, `results/kimi_k31/selfdraft_bytes_model.json`): on the 24 GB laptop the
dense weights (43 GB read per forward after residency) are re-read for every draft token, so self-draft costs **more**
bytes per accepted token than plain decoding at every acceptance p and length k tested (best case p 0.9, k 1: 0.98×).
A drafter that stays in RAM gains with the best k per p: 1.18× (p 0.5, k 1) to 2.09× (p 0.9, k 5) fewer bytes per token (ARCH). Conclusion: on storage-bound
machines the drafter must be RAM-resident; self-draft is a VOID-hardware option (dense weights in fast memory).

**Real-weight self-draft runs (CPU, real Kimi K3.1 weights, one prompt "The capital of France is", 3 positions;
`results/kimi_k31/selfdraft_d4.json`, `selfdraft_d16.json`).** The draft pass keeps D of the 16 routed experts; the
D = 16 run is the CONTROL (same experts, draft code path) and gives the noise floor of the comparison.

| Draft experts D | Draft tokens = reference | Top-10 overlap | Max abs logit delta | Routing capture (mean / min recall) | Expert bytes of the draft | Wall |
|---|---|---|---|---|---|---|
| 16 (control) | 3 / 3 | 10, 10, 10 | 0.40, 0.42, 0.68 | 97.7 % / 75 % | 132.2 GB | 2,573 s |
| 4 | 2 / 3 | 8, 9, 6 | 3.79, 4.48, 5.30 | 81.2 % / 6 % | 35.3 GB (−73 %) | 902 s |

Reading: the control shows the draft path itself is faithful (identical tokens, full top-10); with 4 experts the
logits move ~8× beyond that floor and 1 of 3 tokens differs, while 81 % of the full routes are still captured. Expert
bytes of the draft fall by 73 %, but on the laptop the dense re-read per draft token dominates (bytes model above), so
the decision stands: RAM-resident drafter for the laptop; expert-sparse self-draft for VOID hardware and as a routing
predictor. D = 2 was deprioritised (stopped; logged in the requirements log). One prompt, 3 positions: indicative.

<!-- SELFDRAFT_RESULTS -->

**8.2 Speculation policy units** (`tools/vz_spec_policy.py`, 5 tests): verify-byte model from the real-route union
curve (16 → 27.4 → 38.1 → 47.8 → 59.1 → 69.0 experts per layer for 1–6 tokens), a byte-cost gate (draft only if
expected tokens per verified byte beat plain decode) and an adaptive draft length (Cascade-style test/set phases,
K = 0 allowed, back-off up to 8 rounds). Measured final speed, not acceptance, is the criterion.

**8.3 Streaming (barrier-free) EP (StreamEP principle).** Discrete-event model on the real routes of 92 MoE layers
(ARCH, `results/kimi_k31/ep_stream_sim.json`): when engines re-read expert weights per micro-batch, streaming loses
(0.29–0.99×); with weights resident on the engines it gains 1.15–1.69× (4–16 engines, 4–8 micro-batches, latency
jitter σ 0–0.6). RTL: `rtl/vz_ep_dispatch.sv` (per-engine FIFOs, credits, per-micro-batch completion) — HDL-SIM on
960 real-route descriptors, FORMAL safety proof (k-induction, 3 mutants caught), SYNTH-EST 1,542 LUT / 165 FF.
Not yet connected to `vz_multi_engine2`.

**8.4 What this changes in the plan.** (1) Multi-token verify needs a drafter that does not re-stream the dense
weights: external RAM-resident drafter + verifier with KDA state rollback (434 MB snapshot) comes before self-draft.
(2) Streaming EP is kept for VOID hardware with engine-resident expert shards. (3) Cost-aware prefetch admission
remains the next CPU-side item. No tokens/s, 3X or NVIDIA statement.
