# VOID ZERO — Final Regression Report

## 2026-12-04 (Chief-Architect phase) — current

Run: `python3 tools/run_tests.py --json results/regression_2026-12-04/test_results.json --md
results/regression_2026-12-04/TEST_RESULTS.md --suite-timeout 10800`. Errors count as FAIL; SKIPPED is never counted as
PASS; a suite that exceeds its limit is killed and counted as FAIL (TIMEOUT). The per-suite limit was raised from 2,400 s
to 10,800 s **only** because the new suite `test_full_model_engine` (three whole models in HDL simulation) takes
≈ 4,600-4,900 s; this is a time limit, not an acceptance criterion, and a timeout is still a FAIL.

### Result
| | Full regression | Re-run on the final RTL (after the lint fix) |
|---|---|---|
| Suites | 48 | 18 (every suite that builds or simulates RTL, plus the FPGA flow / backend suites) |
| Tests PASS | **325** | **86** |
| Tests FAIL | **1** (`test_rtl_engine.test_lint`) | **0** |
| Tests SKIPPED | **0** | **0** |
| Sum of suite times | 10,518 s | ≈ 5,830 s |

Files: `results/regression_2026-12-04/TEST_RESULTS.md`, `test_results.json` (full run), `RERUN_FINAL_RTL.md`,
`rerun_final_rtl.json` (re-run). `test_full_model_engine`: 3 PASS (Qwen2.5-0.5B default build, Qwen2.5-0.5B all-options
build, OLMoE-1B-7B); cycle counts identical between the two runs (only the wall-time fields of
`results/full_model/*.json` changed).

### The FAIL (not hidden)
`test_rtl_engine.test_lint` (Verilator `-Wall` on the older `vz_engine` top) failed in the full run: VARHIDDEN
(`start`, `Y` in `vz_moe`), UNUSEDSIGNAL (`mem_rd2`, `PR/PB/PI/PV`) and PINMISSING (the new `vz_moe` ports not connected
in `vz_engine`). Cause: the fused-sigmoid change of this phase (`329beb7`). Fixed in `6983e4f` (renames, lint pragmas
on the intentionally unused signals, ports tied off in `vz_engine`); the remaining `-Wall` warnings of the engine2
builds (WIDTHEXPAND in `vz_qmv_unit`, unused bits in `vz_tile` / `vz_dma_mo`) fixed in `54b2d09`. The full-run JSON
keeps the FAIL; the re-run on the fixed RTL passes all 18 suites, `test_rtl_engine` 11/11. No test or criterion was
changed to obtain this.

### Formal (re-run on the final RTL where the RTL changed)
| Proof | Result | Time |
|---|---|---|
| engine2 sequencer (`fv_engine2.ys`) | PROVEN | 7 s |
| multi-outstanding AXI DMA (`vz_dma_mo`) | PROVEN | 16 s |
| VPU SIMD control, `FP 0` | PROVEN | 22 s |
| VPU SIMD control, `FP 1` (pipelined multiplier, new) | PROVEN | 22 s |
| MX lane (`vz_mx_lane`) | 64 / 64 PROVEN | earlier this phase |
| VC mesh router, 3×3, FW 10, DA 1, V 2 — all 9 positions | **9 / 9 PROVEN** | 538-5,843 s |
| H9 set (mesh router, AXI DMA, Q4 / Q8 lanes) | 135 PROVEN | previous session, RTL unchanged |

The VC router at full parameters (FW 12, DA 2) TIMED OUT (not counted as proven). Not proved: mesh-level deadlock
freedom, `vz_qmv_unit`, `vz_attn2`, `vz_moe`, datapath arithmetic (`REPORT_FORMAL_VERIFICATION.md` §3).

### BLOCKED (unchanged; passing tests say nothing about them)
Real 5 TB SSD; FPGA board run, P&R, timing; NVIDIA GPU benchmark and comparison; energy per token; Kimi K3.1 execution
(checkpoint 1,560 GB, storage); ASIC (PDK / EDA). See the table in §5 below.

---

## 2026-12-03 (previous session) — history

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
