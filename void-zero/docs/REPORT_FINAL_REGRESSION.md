# VOID ZERO — Final Regression Report

Run: 2026-12-03, `python3 tools/run_tests.py --json results/final_regression/test_results.json --md
results/final_regression/TEST_RESULTS.md`, on the final RTL / software of this session. Errors count as FAIL; SKIPPED
is never counted as PASS; every suite has a 2,400 s limit and a suite that exceeds it is killed and counted as FAIL
(TIMEOUT). Labels: MEASURED-CPU (this VM), HDL-SIM (cycles, not hardware), MOCK (software model of the FPGA device).

## 1. Result

| | Count |
|---|---|
| Suites | 40 |
| Tests PASS | **298** |
| Tests FAIL | **0** |
| Tests SKIPPED | **0** |
| Wall time | 1,420 s |

Per-suite table: `results/final_regression/TEST_RESULTS.md`; per-test JSON: `results/final_regression/test_results.json`.

## 2. Formal verification (re-run on the final RTL)

| Set | Proofs | Result | Files |
|---|---|---|---|
| H9: mesh router (6 positions), AXI DMA, Q4 lanes (64), Q8 lanes (64) | 135 | **135 PROVEN** | `results/h9/formal_*.txt` |
| A-items: engine2 sequencer, multi-outstanding DMA, VPU control | 3 | **3 PROVEN** | `results/a_items/formal/` |

`results/h9/formal_mesh_router_x0_y0_failed_before_fix.txt` is a historical record of the proof that failed before
an earlier fix, kept on purpose. Limits of the proofs: `REPORT_FORMAL_VERIFICATION.md` §3.

## 3. System-level checks re-run on the final RTL
- OLMoE-1B-7B layer 3 on `vz_engine2` (Verilator): 3 positions bit-exact vs model, rel ≤ 1.6e-7 vs C runtime, identical
  cycles before / after the last RTL fixes (`results/a5/olmoe_layer.json`, `olmoe_layer_final_rtl.log`).
- Synthesis estimates re-run after the RTL fixes (`results/a_items/synth_summary.json`) — SYNTH-EST, no timing.

## 4. Problems the regression process itself found (not hidden)
1. **First regression attempt hung for > 2 h** in `test_rtl_simd`: every Icarus simulation of `vz_vpu_simd` /
   `vz_attn2` looped forever since commit 175af8c (the Verilator workaround used `always_comb` loops that Icarus
   cannot schedule). An earlier report sentence claiming both simulators agreed was wrong and has been corrected.
   Fixed (generate + continuous assigns); Icarus 8/8 and Verilator 16/16 on the same RTL; VPU formal re-PROVEN. The
   hung run's log is kept as `results/final_regression/hung_run_before_fix.log`.
2. **The test runner had no time limit**, so that hang blocked the run silently. `tools/run_tests.py` now kills a suite
   after 2,400 s and records FAIL (TIMEOUT).
3. **VC router area** (found by the synthesis estimate, not by a test): 162,486 LUT / 50 DSP → 7,681 LUT / 0 DSP after
   removing a 32-bit modulo and variable-index multiplies; behaviour unchanged (`test_rtl_noc_vc` PASS).

## 5. Not tested here — BLOCKED (with reason)
From `results/final_regression/test_results.json` (`blocked`):

| Item | Reason |
|---|---|
| Real external SSD (~5 TB) acceptance | no physical external SSD attached |
| FPGA backend on a real board | no FPGA board / driver; only the MOCK runs |
| NVIDIA GPU benchmark | no NVIDIA GPU / driver / CUDA |
| VOID hardware vs NVIDIA comparison | no VOID hardware |
| Energy per token | no energy counters in this VM |
| RTL on an FPGA (P&R, timing, on-board run) | no board, no vendor tools |
| Kimi K3.1 Pro execution | checkpoint 1,560 GB not available, no ≥ 1.6 TB storage |

Passing tests say nothing about these items. In particular, no test result here is a hardware measurement, and nothing
here shows Kimi running.
