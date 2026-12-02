# EXECUTION LOG — Phase 10E / 11–15

Branch `claude/void-zero-memory-computing-qcfhzy`. Start: `93f79a2` (Phase 10 reports), 113/113 tests PASS.

| Step | Commit | What | Tests after |
|---|---|---|---|
| Phase 0 audit | `45378c6` | `docs/PHASE10E_AUDIT.md` | 113 PASS |
| 10E task 1 | `dad04d1` | predictive expert prefetch: VZX v1 `VPF`, engine hint/observe API, `prefetch_hint`, `olmoe_pf` | + test_void_prefetch 5 |
| 10E task 2 | `ffb8285` | engine paged F32/INT8 KV for the runtime (`attn_core` shared) | + test_void_kv 5 |
| 10E task 3 | `a22473a` | external storage hardening (max_files bug, integrity levels, probe-based disconnection) | test_external 6 → 11 |
| Phase 11 | `c37e7ad` | runtime trace, cycle-aware simulator, sweep, backend registry, architecture spec | + test_void_sim 5 |
| Phases 12–13 | `b013883` | FPGA verification attempt (UNVERIFIED), NVIDIA harness preflight | + test_nvidia_harness 5 |
| Phase 14 | `ef65b3e` | reproducibility manifests + 5-run re-measurement (corrects a 10D claim) | — |
| Phase 15 | `c31e648` | synthetic fixtures (`test_void_tiny`), classified test runner, `olmoe.void` weights → `auto` (compiled program byte-identical), final docs | **139 PASS, 0 FAIL, 0 SKIPPED** |
| Phase 16 | `683318c` | optional AMX-INT8 kernel (`VZ_AMX=1`) + quality/speed measurements | + test_amx 3 |
| Phase 16 | (this commit) | simulated expert placement study (`expert_groups`), report, status | **143 PASS, 0 FAIL, 0 SKIPPED** |

Notable events:
- A benchmark step that tried to drop the system page cache was blocked by the environment and removed (phase 8.1 rule);
  the phase 10C bench evicts only its own file.
- Vendor sites (`www.amd.com`, `docs.amd.com`, …) refused by the environment network policy (403 on CONNECT) → FPGA
  specifications marked UNVERIFIED.
