# VOID ZERO — new architecture (independent of the analysed projects)

```
                 ┌──────────────────────── VOID INTELLIGENCE ENGINE ────────────────────────┐
 tokens ──► TOKEN DRAFTER ──► routes of draft ──► EXPERT PREDICTOR ──► MEMORY INTELLIGENCE ──┐
                 │                               ROUTING ANALYZER       (admission, residency, │
                 ▼                                                       eviction)             │
          SPECULATIVE VERIFIER (Kimi, T = w) ◄── ADAPTIVE SCHEDULER (arrival-order compute,     │
                 │                                canonical reduction, two-priority I/O)        │
                 ▼                                                                             ▼
        VOID runtime (VZX) ──► engines (QMV / VPU / ATTD / MoE router) ◄── DMA ◄── VOID MEMORY ENGINE
                                    multi-engine mesh (EP, multicast)          (PackStore, residency,
                                                                                SSD streaming, cache)
```

Principles: (1) bytes per token is the first-order cost on every non-HBM machine — every unit is judged by bytes
saved or hidden, measured; (2) no unit may change Kimi's output unless a quality gate passes (most are exact by
construction: bit-identical checks); (3) prediction is used only through the cost-aware admission controller, never
blindly; (4) the same scheduling rules map to software (threads) and hardware (DMA queues, mesh multicast).

Status per block: see `docs/VOID_ZERO_MEMORY_ENGINE.md`, `docs/VOID_ZERO_INTELLIGENCE_ENGINE.md`,
`docs/VOID_ZERO_SPECULATIVE_DECODING.md`, `docs/VOID_ZERO_MULTI_ENGINE.md` §7, `VOID_ZERO_MASTER_PROGRESS.md`.

Files changed by this phase: `tools/vz_kimi_real.py` (ffn: S19 / S19b), `tests/test_kimi_real.py`
(TestAsyncExpertFetch), new tools `vz_kimi_async_expert_check.py`, `vz_kimi_trace_predict.py`,
`tools/vz_master_progress.py`, docs listed above. VZM / VZX / VZX-H formats unchanged.
