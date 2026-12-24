# VOID INTELLIGENCE ENGINE — units, status, tests

Each unit is a separate module with its own test. None changes Kimi's outputs: every unit either only predicts /
schedules (checked by recall / bytes / bit-identity), or is gated by a quality test before use.

| unit | role | status | test / evidence |
|---|---|---|---|
| A. VOID EXPERT PREDICTOR | predict layer-l+1 experts | MEASURED: next-router 46–49 % recall @16 (`tools/vz_kimi_route_predict.py`); history / nearest-trace / frequency 22–32 % @16 (`tools/vz_kimi_trace_predict.py`) — **not adopted**; draft-route predictor next | `results/kimi_k31/route_predict.json`, `trace_predict.json` |
| B. VOID ROUTING ANALYZER | routing statistics, union curves, reuse | DONE (offline): multi-token union 16.0 / 27.4 / 38.1 / 47.8 / 59.1 / 69.0 experts per layer for 1–6 tokens; cache sims | `specverify_bytes_model.json`, `expert_cache_sim.json` |
| C. VOID TOKEN DRAFTER | propose k tokens | PARTIAL — expert-sparse self-draft in the executor (`draft_experts`), measured on real weights; bytes model: self-draft LOSES on a storage-bound laptop, a RAM-resident drafter gains 1.3–2.1× (ARCH) — the external drafter is next | `selfdraft_d*.json`, `selfdraft_bytes_model.json`, `TestAsyncExpertFetch.test_expert_sparse_draft` |
| D. VOID SPECULATIVE VERIFIER | verify k tokens in one pass, roll back state | NOT DONE — needs KDA state snapshot (434 MB per snapshot) and MLA cache crop | same |
| E. VOID ADAPTIVE SCHEDULER | order of loading / compute; draft length | PARTIAL — S19 / S19b; `ByteCostDraftGate` + `AdaptiveDraftLength` policy units; streaming-EP model for multi-engine | `async_expert_check*.json`, `tests/test_spec_policy.py`, `ep_stream_sim.json` |
| F. VOID MEMORY INTELLIGENCE | residency, admission, eviction | PARTIAL — residency planner DONE; cost-aware admission designed | `docs/VOID_ZERO_MEMORY_ENGINE.md` |

Hardware mapping (planned): predictor / analyzer = small SRAM table + top-k unit (existing `vz_moe` parallel top-k);
scheduler = DMA descriptor queue with two priorities on `vz_dma_mo`; memory intelligence = host firmware first.

## Integration with the platform runtime (2026-12-24)
None of units A–F runs inside the orchestrated runtime; they remain Kimi-path / offline units with the statuses
above. Model-side decisions that the platform does make: compatibility state, weight-type adaptation (f32 → Q8 →
Q4 → stream) from the budget, numerical gate before READY, recovery policy. The separate *project* intelligence
(code analysis, tasks) is documented in `VOID_ZERO_PROJECT_INTELLIGENCE.md`.
