# VOID ZERO — Completion Report, R phase (2026-12-04, continuation)

Labels: **CPU** measured on this VM · **ARCH-SIM** · **HDL-SIM** (RTL simulation, Verilator / Icarus; cycles with
testbench memory models, no frequency) · **FORMAL** (Yosys SAT k-induction / BMC, z3 BMC: PROVEN / FAILED / TIMEOUT /
BLOCKED) · **SYNTH-EST** (Yosys cell counts, no timing) · **FPGA / ASIC**: never run (BLOCKED).
**Nothing below is a hardware measurement.** No tokens / s, clock frequency, power, energy or comparison with NVIDIA
products is claimed; HDL-SIM cycle reductions are not hardware speed-ups. The Q report
(`docs/VOID_ZERO_COMPLETION_REPORT_Q.md`) is kept unchanged; this report covers the work after it on the same branch.

## 1. Summary
**Interim issue** — written while the 53-suite regression (started at `a8130a4`) is still running; it will be
updated when the run ends.
- Multi-engine (HDL-SIM): multi-word flits, COPYM multicast, resident programs (START_PC), descriptor diffs, expert-parallel
  placement, AXI4-Lite host bridge, whole Qwen2.5-0.5B on 3 engines. OLMoE layer 3: **2.656× on 3 engines, 5.06× on 7
  engines** (cycles, vs one engine), bit-exact output and whole memory.
- Formal: node agent and host bridge PROVEN; sequencer re-run PROVEN; whole-mesh bound TIMEOUT (BLOCKED by tooling); QMV
  OUTS8 / MW8 / W512 still running (no result claimed).
- FPGA: first whole-engine Yosys SYNTH-EST (small parameters) obtained; deployment / driver doc; still no board (BLOCKED).
- Regression so far: 45 of 53 suites finished, 250 tests PASS, 2 FAIL (suite-level, most likely caused by disk-full /
  OOM from concurrent jobs during the run — not yet confirmed; isolated re-runs pending).

## 2. Rules followed
- Same repository, branch and history; nothing deleted (failed / superseded logs kept, e.g. the Q-phase synthesis
  `bad_alloc` log); nothing rewritten from scratch. Development ran in a git worktree of the same repository while the
  regression ran in the main checkout; both are merged on the branch.
- VZM and VZX unchanged. VZX-H unchanged in this phase (the CLIP append-only change of the Q phase stands, with its
  compatibility plan). The multi-engine protocol additions are new commands / an extended field of the mesh flit, not
  a model-format change; old commands behave as before.
- No acceptance criterion lowered or changed; D2 not decided; no NVIDIA code, no CUDA dependency; nothing bought, no
  paid service (z3, an open-source solver, was installed from PyPI).
- Timeouts are FAIL / TIMEOUT, solver out-of-memory is BLOCKED by tooling, missing hardware is BLOCKED. Failures found
  in this phase are listed with their cause and fix (§7), not hidden.

## 3. Multi-engine (HDL-SIM) — `docs/VOID_ZERO_MULTI_ENGINE.md` §6
### 3.1 What was built
| Item | Where | Verified by |
|---|---|---|
| Two-word data flits (WRD2) and two-word host writes (WR2) when DDW ≥ 64; engine2 host port gained a second word | `rtl/vz_engine2_node.sv`, `rtl/vz_engine2.sv` | `tests/test_rtl_multi_engine_r2.py` (data checked word by word) |
| Pipelined COPY (≈ 1 flit / cycle) | node agent | same; 1.011 cycles / word (DDW 32), 0.511 (DDW 64), Q6: ≈ 3 |
| COPYM multicast (one read, one flit per destination) | node agent | same; 1.005 / 0.506 cycles / word / destination |
| Resident programs: START carries the start pc; wrapper register 0x070 START_PC (map v3) | node agent, `rtl/vz_engine2_axi.sv` | `tests/test_rtl_multi_engine_r2.py`, `tests/test_fpga_board_engine2.py` (program at instruction 300 above illegal instructions; busy write refused) |
| Descriptor diffs, WR2 loading, resident-program cache | `tools/vz_tp.py` | OLMoE layer runs (below) |
| **Expert-parallel placement** of routed experts (whole FFN per engine, dataflow-checked) | `tools/vz_tp.py` option `ep` | OLMoE layer runs (below) |
| AXI4-Lite → mesh host bridge (TX / RX flit queues, credits, IRQ, drop counter) | `rtl/vz_mesh_host_axil.sv` | `tests/test_rtl_mesh_host_axil.py` + FORMAL (§4) |
| Whole model on the multi-engine top | `tests/test_multi_engine_full_model.py` | §3.3 |

Multicast is done by the node agent, **not** by in-router replication: it saves memory reads and request flits, not link
bandwidth at the source. Weight-partitioned expert parallelism (each engine storing only its experts) is not
implemented; the EP assignment is static by routing slot.

### 3.2 OLMoE-1B-7B layer 3, 3 decode positions, real routing — scaling and overhead
Every run: output and engine 0's **entire** memory bit-exact vs the single-engine device model; rel vs the C runtime
1.2e-7 – 1.6e-7; all DONE status 0; nothing dropped. Single engine: 2,451,983 / 2,452,255 cycles (positions 1, 2).

| Engines (mesh) | Protocol | Cycles / decode position (pos 1, 2) | Speed-up | Efficiency |
|---|---|---|---|---|
| 1 | — | 2,451,983 / 2,452,255 | 1 | — |
| 3 (2×2) | Q6 protocol, R2 RTL | 1,101,415 / 1,101,687 | 2.226× | 74 % |
| 3 (2×2) | R2 (DDW 64, COPYM, 2-word, resident, diff) | 1,030,760 / 1,030,915 | 2.379× | 79.3 % |
| 3 (2×2) | R2 + expert parallel | 923,353 / 923,314 | 2.656× | 88.5 % |
| 7 (2×4) | R2 + expert parallel | 484,228 / 483,863 | 5.064× / 5.068× | 72.4 % |

All HDL-SIM cycles, testbench memory, latency 0 — not hardware speed-ups.

Overhead (R2 TP, 3 engines): sum of engine busy cycles +10.1 % over the single engine (per-engine x quantisation, per
slice fill / drain); perfectly overlapped they would take 899,793 cycles, so ≈ 131 k cycles (12.7 %) were
communication, host round trips and engine-0-only segments. Expert parallelism cut the busy-cycle overhead to +4.7 %
and the host round trips (START flits 294 → 123).

### 3.3 Whole model on 3 engines
Qwen2.5-0.5B (24 layers, tied LM head over 151,936 tokens), unmodified `lang/qwen2.void`, on `rtl/vz_multi_engine2.sv`
(2×2 mesh, 3 engines, DDW 64), 2 prompt positions + 1 greedy: **PASS**. Tokens [8922, 18145, 3837] → next 14623, same as the
C runtime; logits bit-exact vs the single-engine device model at all 3 positions; engine 0's whole 2^19-word memory
bit-exact. 7,232,576 / 7,235,600 cycles per position vs 18.23 M on one default engine (2.52×, 84 %); logits readback
126,637 cycles. (A single engine with all options reaches 7.50 M at latency 100 — different configuration.)
`results/full_model/qwen2_5_0_5b_multi_engine.json`, HDL-SIM.

## 4. Formal — `docs/REPORT_FORMAL_VERIFICATION.md` §2.9 – 2.11
| Proof | Result |
|---|---|
| node agent `vz_engine2_node`, WN 1 / WN 2 (VC 0 always consumed, injects only on VC 0, VC 1 only when idle, copy-queue occupancy ≤ CQ, two-word write only with WN 2) | **PROVEN** (6-9 s each); mutation `< CQ` → `<= CQ` caught |
| host bridge `vz_mesh_host_axil` (VC 0 never back-pressured, AXI-Lite response hold, flit accounting, TX / RX FIFO integrity) | **PROVEN** (5-6 s); 5 / 5 mutations caught |
| engine2 sequencer re-run after the start_pc / two-word host-port changes | **PROVEN** (7 s) |
| whole-mesh delivery bound, 2×1, z3 5.4.2 via yosys-smtbmc, depth 24 | **TIMEOUT** at 1,800 s (step 8) — not counted; the bound stays **BLOCKED by tooling**; larger meshes not attempted |
| QMV unit OUTS 8 / MW 8 / WDW 512 (re-run, 3 h budget) | **RUNNING** (>1 h 16 min at the time of writing, induction step 2, 371,972 variables) — no result claimed |

## 5. FPGA readiness — `docs/REPORT_FPGA_READINESS.md` §7, `docs/VOID_ZERO_FPGA_DEPLOYMENT.md`
- **Whole-engine SYNTH-EST obtained (small engine parameters).** Root cause of the Q-phase `bad_alloc`: `vz_tile` kept
  16 lane banks in one 2-D array with 16 read ports (Yosys `memory_libmap` blow-up); recoded as one memory per lane
  (behaviour unchanged, re-tested). `vz_engine2_axi` with L 2, AW 10, DMAX 16, IAW 6, QACT_AW 3, DDW 256 and the
  production-size QMV tile: **233,255 LUT cells, 21,018 FF, 140 DSP48E2, 530 RAMB36E2 + 16 RAMB18E2** (Yosys 0.33,
  448 s, `results/a_items/hdl/synth_engine2_small_r4.json`). Not the production engine (VPU L 16, data memory 2^18+
  words), not a vendor result, no packing, timing, frequency or fit claim.
- Board wrapper register map v3 (START_PC), multi-engine host bridge, `fpga/sources_multi_engine2.f`,
  `fpga/yosys/synth_engine2_small.ys`.
- Deployment / driver document: board-top responsibilities, both driver procedures (single engine through the wrapper;
  multi-engine through the bridge with response credits), interrupts, model-loading workflow, on-board verification
  plan. Nothing in it has run on an FPGA; no clock, pin, memory part or timing constraint is invented (templates keep
  `@@` placeholders).
- Still BLOCKED: board + vendor tools (B1 / D1), board documents (B2); P&R, timing, frequency, bitstream, board run.

## 6. MXFP4 D2 — `docs/VOID_ZERO_D2_MXFP4_DECISION.md` §7
Accuracy, area, throughput, memory-bandwidth and compatibility trade-offs of the INT8-activation and FP32-activation
MXFP4 datapaths are written down (FP32 path: fused FMA and a fixed reduction order are needed for bit-exactness, 4·K
activation bytes, ≈ 60 elements / cycle at a 256-bit port; MXFP4 4.25 bits / weight vs Q4G64 4.5; VZM / VZX unchanged,
VZX-H needs a format flag via the CLIP-style append-only procedure). **No option is chosen** — the decision is the
owner's.

## 7. Regression and failures found
Full regression of `a8130a4` (main checkout), **still running**: 45 / 53 suites finished — **250 PASS, 2 FAIL, 0 SKIPPED**.

```
test_amx                 PASS   3  FAIL  0  SKIPPED  0  (20s)
test_bench               PASS   8  FAIL  0  SKIPPED  0  (0s)
test_cluster             PASS   7  FAIL  0  SKIPPED  0  (24s)
test_e2e_hw_path         PASS   1  FAIL  0  SKIPPED  0  (169s)
test_e2e_stack           PASS   3  FAIL  0  SKIPPED  0  (730s)
test_external            PASS  11  FAIL  0  SKIPPED  0  (161s)
test_fpga_backend        PASS  12  FAIL  0  SKIPPED  0  (169s)
test_fpga_board_engine2  PASS   3  FAIL  0  SKIPPED  0  (120s)
test_fpga_flow           PASS   3  FAIL  0  SKIPPED  0  (0s)
test_full_model_engine   PASS   4  FAIL  0  SKIPPED  0  (9838s)
test_h1_recal            PASS   2  FAIL  0  SKIPPED  0  (24s)
test_kimi_adapter        PASS   9  FAIL  0  SKIPPED  0  (14s)
test_kimi_ops            PASS   7  FAIL  0  SKIPPED  0  (0s)
test_multi_engine_e2e    PASS   1  FAIL  0  SKIPPED  0  (611s)
test_mx_pack_d2          PASS   3  FAIL  0  SKIPPED  0  (29s)
test_mxfp4               PASS   7  FAIL  0  SKIPPED  0  (1s)
test_ndp                 PASS   6  FAIL  0  SKIPPED  0  (840s)
test_nvidia_harness      PASS   5  FAIL  0  SKIPPED  0  (131s)
test_ops2                PASS  17  FAIL  0  SKIPPED  0  (1s)
test_quant_awq           PASS   5  FAIL  0  SKIPPED  0  (1s)
test_quant_gptq          PASS   4  FAIL  0  SKIPPED  0  (10s)
test_rtl                 PASS  13  FAIL  0  SKIPPED  0  (299s)
test_rtl_a2_stream       PASS   2  FAIL  0  SKIPPED  0  (40s)
test_rtl_a5              PASS   9  FAIL  0  SKIPPED  0  (320s)
test_rtl_dma_mo          PASS   2  FAIL  0  SKIPPED  0  (2s)
test_rtl_dma_w           PASS   3  FAIL  0  SKIPPED  0  (196s)
test_rtl_engine          PASS  11  FAIL  0  SKIPPED  0  (14s)
test_rtl_fmt             PASS   2  FAIL  0  SKIPPED  0  (1s)
test_rtl_fmul            PASS   1  FAIL  0  SKIPPED  0  (1s)
test_rtl_mesh_vc         PASS   2  FAIL  0  SKIPPED  0  (86s)
test_rtl_multi_engine    PASS   3  FAIL  0  SKIPPED  0  (109s)
test_rtl_mx_lane         PASS   1  FAIL  0  SKIPPED  0  (2s)
test_rtl_noc_vc          PASS   2  FAIL  0  SKIPPED  0  (8s)
test_rtl_simd            PASS  10  FAIL  0  SKIPPED  0  (72s)
test_rtl_topk            PASS   8  FAIL  0  SKIPPED  0  (94s)
test_security            PASS  10  FAIL  0  SKIPPED  0  (54s)
test_serve               PASS   7  FAIL  0  SKIPPED  0  (364s)
test_storage_safety      PASS  21  FAIL  0  SKIPPED  0  (6s)
test_threads_tiny        PASS   3  FAIL  0  SKIPPED  0  (10s)
test_void_dense          PASS   0  FAIL  1  SKIPPED  0  (1385s)
test_void_isa            PASS   7  FAIL  0  SKIPPED  0  (8s)
test_void_kv             PASS   0  FAIL  1  SKIPPED  0  (285s)
test_void_model          PASS   5  FAIL  0  SKIPPED  0  (1311s)
test_void_moe            PASS   6  FAIL  0  SKIPPED  0  (65s)
test_void_parallel       PASS   1  FAIL  0  SKIPPED  0  (399s)
```
**The 2 failures, honestly:** `test_void_dense` ran while the disk was full (ENOSPC, caused by this phase's concurrent
Verilator builds) and `test_void_kv` ran during a kernel OOM kill caused by this phase's concurrent jobs. The cause is
probable, not yet confirmed: the failure texts are read from `test_results.json` when the runner exits, then both suites
are re-run in isolation. The FAILs stay in the run's record either way.

Other failures found and fixed in this phase: board testbench still checked ID 0x565A0002 after the map-v3 bump (my
change) → fixed, 4/4 PASS; ENOSPC errors in `test_vzxh_clip` / `test_e2e_hw_path` → re-run after cleanup, PASS.
Engine-dependent suites re-run on the current RTL: board 4, dma_w 3, topk 8, a2_stream 2, clip 5, e2e_hw 1 — all PASS.

## 8. Models
Preserved, unchanged (HDL-SIM on one engine, tokens identical to the C runtime — MEASURED-CPU):
| Model | Layers | Engine tokens = C runtime | Worst rel logits vs C |
|---|---|---|---|
| Qwen2.5-0.5B | 24 | [16, 15, 15] = yes | 0.052 |
| OLMoE-1B-7B | 16 | [313, 187] = yes | 0.016 |
| OLMo-1B | 16 | [426, 13, 426] = yes | 0.026 |

Plus Qwen2.5-0.5B on 3 engines (§3.3). **Kimi K3.1: NOT RUN** (checkpoint B3 absent); no substitute weights, no result.

## 9. Performance (labelled) and bottlenecks
- HDL-SIM: the cycle counts above (no clock frequency, so no time and no tokens / s).
- SYNTH-EST: 233,255 LUT cells, 21,018 FF, 140 DSP, 530 RAMB36 (small engine, Yosys, no timing).
- No tokens / s, frequency, power, efficiency or NVIDIA comparison is claimed.

Bottlenecks (multi-engine): per-engine x quantisation (+10 % busy cycles), engine-0-only segments (attention, norms,
routing) that do not scale (Amdahl, visible at 7 engines: 72 %), host round trips, slice fill / drain. In the engine: the
QMV subsystem is ≈ 91 % of synthesised cells.

## 10. Remaining hardware / external dependencies
| Blocker | Kind | Needed for |
|---|---|---|
| B1 FPGA board + vendor tools (Vivado / Quartus), D1 board class | hardware + owner decision | vendor synthesis, P&R, timing, frequency, bitstream, any FPGA number |
| B2 verified board documents (pinout, memory part, clocks) | files | real constraints from the templates |
| B3 Kimi K3.1 checkpoint (≈ 1.56 TB), B6 storage | files / hardware | any Kimi run — **NOT RUN**, nothing claimed or substituted |
| B4 NVIDIA GPU | hardware | a measured comparison (none claimed) |
| B5 power meter | hardware | energy, perf / W |
| B7 PDK, SRAM compiler, EDA licences | external | ASIC |
| Solver capacity (memory / a faster engine) | tooling | whole-mesh delivery bound; larger formal configurations |
| Real 5 TB SSD | hardware | storage-streaming measurements at scale |

## 11. Decisions required from the owner
1. **D1 / B1** — board class and whether to acquire a board and vendor toolchain (nothing is bought without approval).
2. **D2** — MXFP4 datapath: INT8-activation or FP32-activation (trade-offs in the D2 document §6-7).
3. **Expert parallelism** — whether to pursue weight-partitioned EP (needs the host to read routing results before
   dispatch, and per-engine weight placement) beyond the static slot assignment implemented here.
4. Whether the next RTL step should be the shared x quantisation (quantise once, multicast INT8 x), the largest
   remaining multi-engine overhead.

## 12. Branch and commit
Branch `claude/void-zero-memory-computing-qcfhzy`; commit: see the `git log` of this file's commit (interim issue).
