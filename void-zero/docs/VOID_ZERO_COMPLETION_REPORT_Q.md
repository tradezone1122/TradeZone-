# VOID ZERO — Completion Report, Q phase (2026-12-04, continuation)

Labels: **CPU** measured on this VM · **ARCH-SIM** · **HDL-SIM** (RTL simulation; cycles, no frequency) · **FORMAL**
(Yosys SAT k-induction / BMC: PROVEN / FAILED / TIMEOUT / BLOCKED) · **SYNTH-EST** (Yosys cell counts, no timing) ·
**FPGA / ASIC**: never run (BLOCKED). Nothing below is a hardware measurement, and no frequency, power, FPGA or ASIC
performance is claimed. The previous report, `docs/VOID_ZERO_FINAL_COMPLETION_REPORT.md`, is kept unchanged; this
report covers the work since then, which continued on the same branch from commit `523d17f`.

## 1. Summary
- **OLMo-1B now runs whole on the engine.** Before this phase it was NOT RUN. Now 16 layers, 5 positions, tokens
  [426, 13, 426] = C runtime = C LLM, and every position is bit-exact against the device model (§3).
- **Three dense / MoE model families now run whole on VOID ZERO's own engine RTL in HDL simulation:** Qwen2.5-0.5B,
  OLMoE-1B-7B and OLMo-1B. All are compiled from VOID LANG, with no NVIDIA / CUDA anywhere in the path.
- **Multi-engine execution exists and runs a real model layer.**
  - A 2×2 virtual-channel mesh connects 3 engine2 instances plus a host port.
  - A tensor-parallel scheduler runs **unmodified** single-engine programs on it.
  - Test case: OLMoE-1B-7B layer 3 compiled from VOID LANG.
    - Output and engine 0's **entire memory** are bit-exact vs the single engine.
    - 1.87× fewer cycles per decode position on 3 engines (HDL-SIM) (§4).
- **Mesh deadlock freedom:**
  - The routing + protocol dependency graph is acyclic for meshes from 2×2 to 16×16, and the negative controls are
    cyclic (STRUCTURAL).
  - The per-router bounded-wait property it relies on is **PROVEN** (FORMAL).
  - A whole-mesh delivery-bound BMC is **BLOCKED** by solver memory (§5).
- **QMV unit formally verified:** AXI master, burst accounting, memory-port bounds and error propagation are PROVEN in
  3 configurations, including the engine's 512-bit / 8-matrix one; 1 configuration TIMED OUT (§5).
- **256-bit general DMA** (`vz_dma_w`): in engine2, and PROVEN at 64 and 256 bits.
- **FPGA preparation:** engine2 board wrapper (AXI-Lite + two AXI4 masters), source list, Vivado build and
  constraints templates (never run), and board / memory / toolchain requirements (§6).
- **Full regression on the final RTL: see §7.**

## 2. Rules followed
- **Repository and history.**
  - Same repository and branch; history not rewritten.
  - Nothing deleted: no file, model, test or result. The stale worktree regression at `523d17f` was stopped, not
    deleted, and its partial log is kept (§7).
  - Nothing rewritten from scratch.
- **Formats.**
  - VZM and VZX are unchanged.
  - VZX-H changed **once**: VPU op 20 CLIP, append-only.
  - The CLIP change has a written compatibility plan (`docs/VZXH_COMPAT_CLIP.md`) and tests:
    - v1 and the other undefined ops are still rejected;
    - the microcode ROM prefix is unchanged;
    - SIMD RTL is bit-exact at 4 / 8 / 16 lanes.
- **Acceptance criteria.** None lowered or changed. Decision D2 (MXFP4) is not chosen. The A7 gate is unchanged.
- **Dependencies and spending.** No NVIDIA code, no CUDA dependency. Nothing bought, no paid service.
- **Reporting conventions.** A timeout counts as FAIL / TIMEOUT. Solver out-of-memory counts as BLOCKED by tooling.
  Missing hardware counts as BLOCKED.

## 3. Full models on the engine (HDL-SIM)
`docs/VOID_ZERO_FULL_MODEL_ENGINE.md`, `tests/test_full_model_engine.py`, `results/full_model/*.json`.

| Model | Tokens (engine = C runtime = C LLM) | Bit-exact | Cycles / token | Max logit rel vs C (bound) | Status |
|---|---|---|---|---|---|
| Qwen2.5-0.5B Q4 (default build) | [16, 15, 15] | 5/5 | 18.23 M | 0.0516 (0.156) | PASS (previous phase; re-run in §7) |
| Qwen2.5-0.5B Q4 (all options, latency 100) | [16, 15, 15] | 5/5 | 7.50 M | 0.0516 (0.156) | PASS (previous phase; re-run in §7) |
| OLMoE-1B-7B Q4-AW | [313, 187] | 3/3 | 46.3–48.4 M | 0.0160 (0.043) | PASS (previous phase; re-run in §7) |
| **OLMo-1B Q4 / Q8 mix** | **[426, 13, 426]** | **5/5** | **66.35–66.37 M** | **0.0261 (0.076)** | **PASS (new)** |
| Kimi K3.1 | — | — | — | — | NOT RUN, not claimed (no weights, B3) |

OLMo needed three things that did not exist, each built and tested without changing any criterion:
- the CLIP VPU op (`clip_qkv`);
- the weight-less LayerNorm, translated with existing commands;
- the Q8 "split" layout for K = 8,192, because the tile group counter is 8 bits.

## 4. Multi-engine architecture and execution (HDL-SIM)
`docs/VOID_ZERO_MULTI_ENGINE.md`.
- **RTL.**
  - `rtl/vz_engine2_node.sv`: mesh node agent; requests on VC 1, responses / peer data on VC 0, which is always
    consumed.
  - `rtl/vz_multi_engine2.sv`: X×Y mesh with a host port, one engine2 + agent per other node, and per-engine AXI
    ports.
- **Unit tests** (`tests/test_rtl_multi_engine.py`, 3/3 PASS):
  - tensor-parallel QMV + engine-to-engine gather + SiLU, bit-exact vs a single engine;
  - cyclic COPY rings 0→1→2→0 and back (600 words each), all delivered and checked;
  - requests refused while running: counted, flagged, memory unchanged.
- **Integration** (`tools/vz_tp.py`, `tests/test_multi_engine_e2e.py`, PASS).
  - Path: VOID LANG → voidc → VZX → VZX-H → tensor-parallel scheduler → 3 engines.
  - Workload: OLMoE-1B-7B layer 3 with real routing, 3 positions.
  - Results:
    - output bit-exact at every position;
    - engine 0's whole 262,144-word memory bit-exact;
    - rel vs C full model 1.2e-7 – 1.6e-7;
    - 1,312,371 vs 2,451,983 cycles per position = **1.87×**.
  - Overhead: broadcast and gather carry one word per flit, plus host round trips. Next steps listed in the doc.

## 5. Formal results (`docs/REPORT_FORMAL_VERIFICATION.md`)
| Proof | Result |
|---|---|
| `vz_dma_w` AXI master, DW 64 / 256 | PROVEN (147 s / 446 s) |
| `vz_qmv_unit` OUTS 2 MW 1 W 256 · OUTS 4 MW 1 W 256 · OUTS 4 MW 8 W 512 | PROVEN (16 s · 21 s · 35 s) |
| `vz_qmv_unit` OUTS 8 MW 8 W 512 | **TIMEOUT** (3,600 s) — not counted |
| VPU SIMD control FP 0 / FP 1 after the CLIP change; engine2 sequencer | PROVEN (re-run) |
| VC router bounded wait + all A6 properties, 3×3 centre | **PROVEN** (5,541 s) |
| Mesh CDG (routing + protocol), 2×2 … 16×16; 4 negative controls | acyclic; controls cyclic (STRUCTURAL) |
| Whole-mesh delivery BMC 2×2 / 2×1 | **BLOCKED** (minisat out of memory; 2×1 short depths only; counterexamples are legal 7-10-cycle latencies) |
| `vz_moe` streaming top-k queue (R8) | **PROVEN** (k-induction, 54 s; a mutation of the tie rule is caught) |

## 6. FPGA readiness
Details: `docs/REPORT_FPGA_READINESS.md` §6 / §6a.

| Area | State |
|---|---|
| RTL of one engine (sequencer, SIMD VPU, QMV, attention, MoE, DMA) | complete for the supported models; bit-exact in HDL-SIM on 3 whole models |
| Board wrapper `vz_engine2_axi.sv` (AXI-Lite + 2 × AXI4, 64-bit addresses, IRQ) | written; HDL-SIM tested through AXI-Lite |
| Formal coverage of board-facing logic | DMA AXI masters (64 / 256-bit) and QMV AXI master PROVEN; sequencer PROVEN; AXI-Lite slave: simulation only |
| Synthesis | per-unit Yosys SYNTH-EST only; **whole engine FAILED** here (Yosys `memory_libmap` out of memory at 5 / 6 / 7.5 GB, 3 attempts) — no whole-engine LUT / FF / BRAM figure is claimed |
| Constraints / Vivado build scripts | templates with explicit placeholders (clock, pins, memory part); **never run** |
| Place-and-route, timing, frequency, bitstream, board run | **BLOCKED** (B1 board + vendor tools, B2 board documents, D1 board class) |
| Software side | `VZ_BK_FPGA` backend with a MOCK device; a real driver needs the board |

Assessment: the design is ready to be handed to a vendor flow on a chosen board; nothing about FPGA resources, timing,
frequency or performance is known yet.

## 7. Regression
**Status at the time of writing: IN PROGRESS — not yet complete, so no final regression claim is made here.**

- Run: `tools/run_tests.py`, 53 suites, at commit `a8130a4` (the final lint fix), started 2026-12-04 12:11 UTC.
  Outputs: `results/regression_2026-12-04b/` (`RUN_INFO.txt` now; `test_results.json` / `TEST_RESULTS.md` when it ends).
- Per-suite timeout raised from 10,800 s to 14,400 s because `test_full_model_engine` now also runs OLMo-1B whole
  (≈ 5,300 s on its own; ≈ 10,200 s for the suite). A timeout still counts as FAIL.
- Finished so far: 9 / 53 suites, **54 tests PASS, 0 FAIL, 0 SKIPPED** — test_amx 3, test_bench 8, test_cluster 7,
  test_e2e_hw_path 1, test_e2e_stack 3, test_external 11, test_fpga_backend 12, test_fpga_board_engine2 3,
  test_fpga_flow 3. `test_full_model_engine` (Qwen ×2, OLMoE, OLMo, all whole) is running.
- Commits after `a8130a4` changed documentation, results and the `ifdef FORMAL` block of `rtl/vz_moe.sv` only (no
  simulation or lint effect).
- The earlier run at `523d17f` (before the lint fix) was stopped; its partial log is kept.

This section will be replaced with the full totals when the run ends.

## 8. Remaining blockers
| Blocker | Kind | Needed for |
|---|---|---|
| B1 FPGA board + vendor tools (Vivado / Quartus), D1 board class | hardware + owner decision | P&R, timing, frequency, bitstream, any FPGA number |
| B2 verified board documents (pinout, memory part, clocks) | files | constraints templates → real XDC |
| B3 Kimi K3.1 checkpoint (≈ 1.56 TB), B6 storage | files / hardware | any Kimi run (never claimed) |
| B4 NVIDIA GPU | hardware | measured comparison (CUDA / Blackwell remain references only) |
| B5 power meter | hardware | energy, perf/W |
| B7 PDK, SRAM compiler, EDA licences | external | ASIC (A8) |
| D2 MXFP4 datapath choice | owner decision | A7 completion (`docs/VOID_ZERO_D2_MXFP4_DECISION.md` §6 lists the trade-offs; nothing chosen) |
| SMT solver (e.g. an open-source one installed in the environment) | external tool | whole-mesh delivery bound, larger QMV proof configurations |
| Patent PDF | file | patent review |

## 9. Next steps
1. Finish the regression above; fix any failure without changing a criterion; publish the totals.
2. Owner decisions: D1 board class and B1 board + vendor toolchain (nothing is bought without approval); D2 MXFP4 path.
3. With a board: fill the constraints from the board documents (B2), run vendor synthesis / P&R of `vz_engine2_axi`,
   then run Qwen2.5-0.5B / OLMoE / OLMo on it and compare bit for bit with the HDL-SIM references in `results/full_model/`.
4. Multi-engine: multi-word data flits and multicast for broadcast / gather, resident programs, expert-parallel
   placement, an AXI-Lite / PCIe → mesh host bridge.
5. Formal: QMV OUTS 8 with a longer budget; whole-mesh delivery bound once an SMT solver or more memory is available.
