# VOID MEMORY ENGINE — status, measurements, design (Kimi K3.1 Pro first)

Labels: CPU = measured in this container (real Kimi weights over the network); ARCH = model from measured inputs.
Idea sources are listed in `docs/research/EXTERNAL_PROJECTS_ANALYSIS.md`; all code is VOID's own.

## 1. The ten functions — what exists

| # | function | status | evidence / numbers |
|---|---|---|---|
| 1 | Expert cache | PARTIAL — simulated on real routes, not in the Kimi path | LRU 0 % hits, layer-pinned 10–15 % (`expert_cache_sim.json`) |
| 2 | Predictive expert loading | MEASURED, not adopted | next-router 46–49 % recall @16; history / nearest-trace 32 % @16, wastes ≈ 190 MB / layer / token (`route_predict.json`, `trace_predict.json`) |
| 3 | Asynchronous storage streaming | DONE (S19) | dense next-layer prefetch + non-blocking chunked expert fetch; bit-identical; decode expert wait −19 % (`async_expert_check.json`) |
| 4 | Layer-pinned cache | NOT DONE in the Kimi path | sim says 10–15 % hits: low priority |
| 5 | Residency planner | DONE (S18) | bit-identical; −46 % decode reads on layers 0–3; −18 % whole model at 14 GiB (ARCH) |
| 6 | Adaptive eviction | NOT DONE | design §3 (priority = measured reuse × layer distance) |
| 7 | Zero-copy transfer | DONE for MXFP4 experts (S16) | 14.4 → 0.01 ms per matrix, bit-identical |
| 8 | I/O queue management | PARTIAL | two pools (dense `hub.bg`, experts `xbg`); demand-over-prefetch priority not needed until prefetch is enabled |
| 9 | Expert prefetch scheduler | UNIT + ARCH eval | cost-aware admission §3 (`PrefetchAdmission`, 3 tests); not yet wired into the executor |
| 10 | Persistent expert storage | DONE for dense (PackStore, SHA-checked); experts read in checkpoint format | expert packs + O_DIRECT: NOT DONE |

## 2. Measured S19 / S19b (CPU, layers 0–3, prefill of the reference prompt + 2 decode tokens, 2 rounds, mean)

| phase | A blocking: wall / expert wait | B S19: wall / expert wait | change |
|---|---|---|---|
| prefill | 70.1 s / 46.1 s | 68.5 s / 41.0 s | wall −2.3 %, wait −11 % |
| decode 1 | 37.4 s / 13.0 s | 34.8 s / 10.5 s | wall −6.8 %, wait −19 % |
| decode 2 | 35.6 s / 12.7 s | 34.2 s / 10.5 s | wall −3.9 %, wait −17 % |

Hidden states bit-identical in all 4 runs. Why only this much: the overlap window is the MoE latent projection +
shared expert (≈ 3 s on 3 MoE layers) while the expert fetch takes 10–13 s over the network; the fetch is bandwidth
bound. On a laptop SSD the ratio will differ and must be measured there.

S19b (arrival-order compute, chunks of 2; `results/kimi_k31/async_expert_check_s19b.json`): bit-identical in all 4
runs; no measurable gain over S19 here — round 0 matched S19, round 1 had a network stall (decode 2 expert wait
20.5 s) larger than the effect. Kept: exact, and useful when arrival order varies (SSD queues).

## 3. Cost-aware prefetch admission (built as a unit; evaluated on real routes)

Admit a predicted expert for prefetch only if the predicted bytes fit in the compute shadow:
`budget = bw_ewma × (safety × compute_ewma(layer) − queue_wait_ewma − issue_ewma) − inflight`, candidates sorted by
predicted probability × (1 / bytes); account per token: covered, late, uncovered, wasted, cancelled bytes. With the
measured predictors (recall ≤ 49 % at 16) and a fetch already ~4× longer than the compute shadow, the budget is near
zero on this machine — i.e. the controller will correctly refuse most prefetch. Its value appears with (a) draft-route
predictions (much higher expected precision) and (b) faster storage.

**Built** (`tools/vz_prefetch_admission.py`, class `PrefetchAdmission`; `tests/test_prefetch_admission.py`, 3 tests):
rank r of the predicted list is admitted iff it fits in the compute window's link budget
(`floor(window × link bandwidth / expert bytes)`) and its causal per-rank hit estimate is ≥ `p_min`; nothing is
admitted beyond the window, because a late prefetch delays the demand fetches behind it.

**Evaluated** (ARCH trace model on REAL Kimi routes, 8 positions × 92 MoE layers, causal similarity-trace predictor;
time in units of one 17.5 MB expert transfer; ρ = experts that fit on the link during the compute window;
`results/kimi_k31/prefetch_admission.json`). Stall after routing, per layer (no prefetch = 16.0):

| ρ | fixed top-16, FIFO queue | fixed top-32, FIFO | window-bounded | cost-aware p ≥ 0.3 (wasted MB/layer) |
|---|---|---|---|---|
| 2 | 24.98 | 37.07 | 15.13 (19.8 MB) | 15.48 (5.4 MB) |
| 4 | 22.98 | 35.07 | 14.36 (41.3 MB) | 15.11 (10.9 MB) |
| 8 | 18.98 | 31.07 | 13.00 (87.7 MB) | 14.72 (18.0 MB) |
| 16 | 10.98 | 23.07 | 10.98 (192.7 MB) | 14.71 (18.6 MB) |

Findings: (1) with a FIFO I/O queue, a fixed prefetch larger than the window is **worse than no prefetch**
(stall up to +56 % at ρ 2); (2) bounding admission by the window is never worse than no prefetch; with a cancelling
queue, fixed-W and window-bounded become equal, so the window bound is required for FIFO queues and harmless
otherwise; (3) `p_min` trades bytes for stall: at ρ 16, p ≥ 0.3 keeps 26 % of the window's saving with 10 % of its
wasted bytes. The predictor (31 % recall) caps the gain at ≈ 5 of 16 transfers per layer; draft-route prediction is
the way to a larger gain. Not yet wired into `tools/vz_kimi_real.py`: it needs a runtime predictor there first.

## 4. Laptop (24 GB RAM, external SSD) — what must be measured there

SSD sequential / random-4 MiB bandwidth at QD 1–32; bytes per token (ARCH 30–84 GB); RAM split (resident dense /
expert cache / KV); hit rates; expert wait; end-to-end decode time. Not available in this container.

## Integration with the platform runtime (2026-12-24)
What the general runtime (orchestrator → `vz_llm`) actually uses:

| function | in the platform runtime? |
|---|---|
| residency choice RAM vs STREAM per model | YES: `plan_load` from kernel numbers, engine `set_mem_limit` (CPU MEASURED: RAM / STREAM tokens identical) |
| asynchronous layer streaming (ring + I/O threads) | YES: engine STREAM mode |
| admission / refusal with a reason | YES: orchestrator + engine limit |
| loader I/O errors surfaced (no silent wrong weights) | YES: L1 fix, `tests/test_loader_errors.py` |
| expert cache, predictive loading, prefetch scheduler, adaptive eviction | NO: still Kimi-path or simulator-only units (statuses above unchanged); not reported as integrated |

No optimisation was switched on here without a measured gain. Disabled or not adopted: predictive expert loading
(wastes ≈ 190 MB / layer / token) and the LRU expert cache (0 % hits).
