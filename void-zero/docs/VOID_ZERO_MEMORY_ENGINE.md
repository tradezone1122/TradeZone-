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
| 9 | Expert prefetch scheduler | DESIGN | cost-aware admission §3 |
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

## 3. Cost-aware prefetch admission (next; design)

Admit a predicted expert for prefetch only if the predicted bytes fit in the compute shadow:
`budget = bw_ewma × (safety × compute_ewma(layer) − queue_wait_ewma − issue_ewma) − inflight`, candidates sorted by
predicted probability × (1 / bytes); account per token: covered, late, uncovered, wasted, cancelled bytes. With the
measured predictors (recall ≤ 49 % at 16) and a fetch already ~4× longer than the compute shadow, the budget is near
zero on this machine — i.e. the controller will correctly refuse most prefetch. Its value appears with (a) draft-route
predictions (much higher expected precision) and (b) faster storage.

## 4. Laptop (24 GB RAM, external SSD) — what must be measured there

SSD sequential / random-4 MiB bandwidth at QD 1–32; bytes per token (ARCH 30–84 GB); RAM split (resident dense /
expert cache / KV); hit rates; expert wait; end-to-end decode time. Not available in this container.
