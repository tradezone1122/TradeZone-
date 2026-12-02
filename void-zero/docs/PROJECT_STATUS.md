# VOID ZERO — PROJECT STATUS (after Phase 10E–15 work)

Legend: COMPLETE · PARTIAL · NOT IMPLEMENTED · BLOCKED · FAILED. "Software" = runs on this CPU; "SIMULATED" = cycle
model; nothing below is a measurement of VOID hardware (none exists).

## Final objectives
| Objective | Status | Evidence / reason |
|---|---|---|
| A. GPU independence on VOID hardware | **BLOCKED** | no VOID hardware; complete models run on the VOID software stack on a CPU, which does not meet the objective (docs/13) |
| B. Compete with / outperform NVIDIA | **BLOCKED** | no NVIDIA GPU, no VOID hardware; harness refuses to produce numbers (docs/PHASE13) |
| Levels 1–5 (functional independence … architectural advantage) | **BLOCKED** | as above |

## Components
| Component | Status |
|---|---|
| VOID LANG v0 (+ `prefetch_hint`) | COMPLETE (software) |
| Compiler, VOID IR, passes, register allocation | COMPLETE |
| VOID ISA v0 / VZX v0 | COMPLETE; v1 (`VPF`) COMPLETE; further v1 opcodes NOT IMPLEMENTED (spec) |
| Runtime: CPU reference backend | COMPLETE |
| Runtime: NDP backend | PARTIAL (emulated device process, same CPU) |
| Runtime: FPGA backend | BLOCKED (declared in the registry; no device) |
| Dense models (OLMo-1B, Qwen2.5-0.5B), MoE (OLMoE-1B-7B) in VOID LANG | COMPLETE (bit-exact vs engine) |
| Streaming integration (planner, ring, expert cache, memory limit) | COMPLETE |
| Predictive expert prefetch in the runtime | COMPLETE (+28% decode at 12 slots, measured) |
| Paged / INT8 KV in the runtime | COMPLETE (F32 exact; INT8 approximate, model-dependent quality) |
| Parallel element-wise instructions | COMPLETE (4–5× per op at T=128; model-level prefill gain within noise, docs/PHASE14) |
| External SSD software | COMPLETE in software (simulated volume); **5 TB physical test BLOCKED** |
| Execution trace + cycle-aware simulator | PROTOTYPE (SIMULATED; model error vs CPU +1%…+52%) |
| Architecture spec + bottleneck analysis | DESIGN (docs/PHASE11_ARCHITECTURE_SPEC.md) |
| FPGA platform verification | BLOCKED / UNVERIFIED (vendor sites unreachable) |
| NVIDIA harness | COMPLETE preflight; measurements BLOCKED |
| Benchmark reproducibility (manifests, ≥5 runs, statistics) | COMPLETE for new benchmarks; older results have no manifest |
| AMX-INT8 prefill path (opt-in `VZ_AMX=1`) | COMPLETE (measured: prefill ×2.1–2.4 Qwen, +19–48% OLMoE; not bit-identical → not Exact Mode) |
| Striped expert placement | SIMULATED (2.3× decode on the PIM preset vs fixed groups) |
| Activation-aware 4-bit re-quantisation | NOT IMPLEMENTED (planned) |
| Custom VOID processor | DESIGN / RESEARCH REQUIRED |

## Tests
143 PASS, 0 FAIL, 0 SKIPPED (17 suites, `docs/TEST_RESULTS.md`, after phase 16); 5 hardware acceptance tests BLOCKED.

## Failed / corrected claims (kept visible)
- docs/10D "VOID prefill +20–35% vs engine" → under 5-run protocol within noise (docs/PHASE14).
- Simulator over-predicts OLMo on the CPU by +52% (docs/PHASE11 §3).
