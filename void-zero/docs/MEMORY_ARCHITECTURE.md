# VOID ZERO — Memory Architecture

Status per component (software on this CPU unless marked SIMULATED / RTL). Detailed reports: docs/07 (residency),
docs/08 (adaptive, safety, KV), docs/10B (runtime streaming), docs/10C (external SSD), docs/PHASE10E_* (prefetch, KV,
SSD hardening), docs/HARDWARE_DESIGN.md (banks in RTL).

| Component | Where | Status | Evidence (measured unless marked) |
|---|---|---|---|
| Memory planner (residency of dense layers, expert slots, embedding) | `tools/vz_planner.py`, `vz_llm_set_plan` | COMPLETE | OLMoE Q4 under 512 MB…6 GB cgroup limits: 1.5–2.3× faster than phase-7 policy, bit-identical outputs (docs/07) |
| Adaptive allocation (budget changes at run time) | `tools/vz_adaptive.py`, `vz_llm_resize_experts` | COMPLETE | 768→2048 MB: ~2× faster; 2048→1024 MB shrinks instead of failing (docs/08) |
| Dense-layer residency cache | `src/vz_llm.c` | COMPLETE | dense layers read once, zero re-reads (docs/07) |
| Streaming (O_DIRECT ring, layer order, read-ahead) | `src/vz_llm.c`, runtime `layer_acquire/release` | COMPLETE | VOID runtime streaming bit-identical to engine, identical expert traffic (docs/10B) |
| Expert cache + eviction (LRU per layer partition) | `src/vz_llm.c` | COMPLETE | hit rate 37→74% with prefetch (docs/PHASE10E) |
| Predictive expert prefetch (pre-gating / table; `VPF`) | engine + VZX v1 | COMPLETE | decode 5.94→7.60 tok/s (+28%, distinct over 5 runs), recall 85.5%, 16 MB/token wasted reads |
| Paged KV cache, F32 / INT8 | `vz_llm_set_kv`, runtime `vz_rt_set_kv_mode` | COMPLETE (F32 exact; INT8 approximate) | OLMoE 2048 ctx: 528→136 MB, ppl +0.28%; Qwen 4096: 97→26 MB, ppl +3.9% |
| Memory limits / pressure handling | `vz_llm_set_mem_limit`, KV reservation, budget engine | COMPLETE | 0 OOM kills vs 10/14 for the old policy when context grows (docs/08) |
| Integrity (FNV-64 per tensor) and recovery | `vzm_checksum`, `vz_llm_verify*`, re-read on mismatch | COMPLETE | corruption injection tests (`test_void_stream`, `test_storage_safety`); recovery limited to streamed / resident layers (documented) |
| Input validation of model / program files | `validate_*` in `vz_llm.c`, `vz_rt.c` | COMPLETE (phase 17) | 0 crashes in 1200 fuzzed files (docs/SECURITY_AUDIT.md) |
| External SSD (detect, index, fingerprint, disconnect handling) | `tools/vz_external.py` | COMPLETE in software (simulated loop-device volume) | 11 tests; **5 TB physical SSD: BLOCKED** (no device) |
| DMA abstraction | ISA `VDMA` | DESIGN (spec only); streaming engine does the transfers in software; RTL host port stands in for DMA | — |
| Bank scheduling | SIMULATED (`tools/void_sim`); RTL: row-striped banks, conflict-free by construction | SIMULATED + RTL prototype | striped experts: idle tiles 66→22% (SIMULATED); RTL tile 1027 cycles for 1024 ideal |
| Near-bank compute (PIM) | design point `void_pim_128t` | SIMULATED / DESIGN | 0.28 ms/token OLMoE decode (SIMULATED, not hardware) |

Real-SSD acceptance test (prepared, not run): docs/10C §acceptance and `tools/vz_hw_suite.sh` — sequential and random
read bandwidth, model load and decode under a memory limit, fingerprint verification, disconnect/reconnect, all in a
work directory the tool creates; never writes outside it; never drops the page cache without approval.
**No claim of 5 TB validation is made.**
