# VOID ZERO — Architecture Specification (current)

The full layered specification is docs/PHASE11_ARCHITECTURE_SPEC.md (v0.2). This page is the current summary and
records what changed in phase 16–17.

| Layer | Component | Status | Spec |
|---|---|---|---|
| Language | VOID LANG v0 (+ `prefetch_hint`) | IMPLEMENTED | docs/09, docs/09_1 |
| Compiler / IR | voidc (lexer, parser, types, VOID IR, fuse / dce / placement / exactness, register allocation, VZX writer) | IMPLEMENTED | docs/09_1 |
| ISA | VOID ISA v0 (12 tensor opcodes) + v1 (`VPF`), load-time validation | IMPLEMENTED | docs/ISA_SPEC.md |
| Runtime | CPU reference, NDP (emulated), FPGA (declared, unavailable), streaming, paged KV, trace, backend registry | IMPLEMENTED | docs/10B, docs/PHASE10E_* |
| Compute engine software | Q4G64/Q8G64/F32 VNNI kernels (Exact Mode), optional AMX prefill (approximate) | IMPLEMENTED | docs/PHASE16 |
| Memory architecture | planner, residency, streaming, prefetch, expert cache, paged KV, limits, integrity | IMPLEMENTED (software) | docs/MEMORY_ARCHITECTURE.md |
| Quantisation | Q4G64, Q8G64, mixed, activation-aware Q4G64 | IMPLEMENTED | docs/QUANTIZATION_REPORT.md |
| Cycle-aware simulator | presets cpu4_calibration, cpu4_kernel_curve (phase 17), fpga_hbm_32t, void_pim_128t | PROTOTYPE (SIMULATED) | docs/PHASE11_EXECUTABLE_SIMULATOR_REPORT.md, docs/BENCHMARK_REPORT.md |
| Hardware RTL | QMV lane, tile, ring NoC, network interface, 4-tile cluster | RTL PROTOTYPE (HDL simulation, synthesis estimates) | docs/HARDWARE_DESIGN.md |
| FPGA implementation | — | BLOCKED (no board / vendor tools) | docs/PHASE12 |
| VOID processor (silicon) | — | DESIGN / RESEARCH | docs/15 |

Design principles (unchanged): weights are stationary next to compute; activations move, weights do not; one tensor
instruction per large operation; deterministic ordered reductions (Exact Mode); every backend is checked against the
CPU reference; simulated and measured results are always labelled.

Phase 17 changes: untrusted-input validation of VZM / VZX; activation dump points for calibration; activation-aware Q4;
RTL of the QMV path; measured kernel-cost curve in the simulator.
