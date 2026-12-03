# VOID ZERO — FINAL ROADMAP

Supersedes docs/ROADMAP.md (kept for history). Every step has a measurable gate (PASS / FAIL), never an assumption.
"Here" = can be done in this environment; otherwise the blocker from docs/FINAL_BLOCKERS.md is named.

## Done in the final audit
| Step | Result |
|---|---|
| On-tile fp32 epilogue (roadmap step 1) | **done**: bit-exact vs the specified order on real OLMoE wq/wo; one value per row (32× fewer result words); +12.6 k LUT, +24 DSP per tile (estimate) |
| Storage-safety tests independent of host disk fill | **done**: explicit margin in tests, default policy unchanged and tested (21/21) |
| KV sessions + multi-request scheduler | **done**: interleaved requests bit-identical to running alone; ASan clean |
| Kimi K3.1 Pro architecture audit | **done** from the real config (NOT SUPPORTED; gap list) |

## Milestone H1 — the next step toward a physical VOID processor (exact)
**"One VOID tile computes a real model matrix on an FPGA board, bit-exactly, with measured throughput."**
| # | Step | Where | Gate |
|---|---|---|---|
| H1.1 | Pipeline the fp32 epilogue (registered mul/add stages; interleave rows in the accumulation loop) | here | **PASS** (EPI = 2): bit-exact 128/128 on OLMoE wq/wo incl. stall + reset; register path 32 vs 124 cells |
| H1.2 | Scale/min packet type in `vz_tile_node`, EPI = 1 in the cluster | here | **PASS**: packet types 7/8, cluster EPI = 2 96/96 bit-exact |
| H1.3 | Board wrapper: clock/reset, AXI/PCIe DMA host interface, constraints | here (generic) + board choice | **PASS (generic part)**: `rtl/vz_axi_tile.sv`, lint clean, 23–24/24 simulation checks; board top waits for the board |
| H1.4 | Choose the board from verified vendor data | **B2** | requirements written (docs/H1_BOARD_REQUIREMENTS.md); choice = owner, vendor data UNVERIFIED |
| H1.5 | Place & route, timing closure, bitstream | **B1** | templates only (`fpga/`), never run |
| H1.6 | `VZ_BK_FPGA` runtime backend for `VQMV` | here (code) + **B1** (run) | **code PASS against the MOCK model only** (test_fpga_backend 12/12); real-board run BLOCKED |
| H1.7 | Recalibrate the simulator's FPGA preset with H1.6 | B1 | error ≤ 20% or the model is changed — **workflow PASS** (`tools/void_sim/recalibrate_fpga.py`, tests/test_h1_recal.py: least-squares fit, 20 % acceptance, refuses to label non-hardware data as measured; dry run on HDL-simulation tile cycles). Real recalibration BLOCKED (B1) |

## After H1
| # | Step | Needs | Gate |
|---|---|---|---|
| 2 (H2/H3/H5) | Q8 lane, vector unit (NORM / MAP / softmax), router; whole `VDSP` of one expert in HDL simulation | here | outputs vs engine within documented float tolerance — **PARTIAL PASS**: Q8 + FP32 lanes, VPU (16 ops), MoE routing / combine bit-exact vs model and accurate vs f64 (docs/H2_H9_RTL.md). ROPE and the whole VDSP of one expert in one RTL run: **not done** (sequencer cannot drive QMV tiles) |
| 3 (H4/H6) | Attention unit + KV banks; VZX sequencer (control core) | here | a full OLMoE layer in HDL simulation, bit-exact vs a reference model — **PARTIAL**: attention head + VZX-H sequencer bit-exact; real VZX programs (NORM / MAP / SROUTE) translated and run vs the C runtime. A full OLMoE layer: **DONE in HDL-SIM** (A5, layer 3, 3 positions, rel ≤ 1.6e-7 vs C runtime) |
| 4 (H7/H8/H9) | External memory controller + DMA engine, resident weights, mesh NoC | here (RTL) + B1 (run) | bytes/token and tokens/s on the board — **RTL PASS** (AXI DMA, mesh, formal proofs); memory controller = vendor IP (B1/B7); board numbers BLOCKED (B1) |
| 5 | Whole model on the FPGA prototype | B1 | tokens/s, ppl identical to the CPU path |
| 6 | Energy per token | B5 | J/token measured |
| 7 | NVIDIA comparison, levels 1–5 of docs/14 | B4 + step 5 | docs/14 rules; no claim before this |
| 8 | Silicon | B7 | — |

## Architecture follow-ups from docs/ARCHITECTURE_REVIEW.md (open, here, RTL)
| # | Step | Gate |
|---|---|---|
| A1 | SIMD VPU (8–16 fp32 lanes), pipelined fp add / mul | HDL-SIM bit-exact vs model; attention cycles per n·D ≤ 1.5 (today 11.5) |
| A2 | Attention QKᵀ / P·V on the MAC array, online softmax streaming | one OLMoE head at n = 1024 bit-exact; K/V never fully resident |
| A3 | Parallel top-k unit | Kimi routing (E 896, k 16) ≤ 2 000 cycles (today 74 703) with identical ids |
| A4 | 256/512-bit DMA, several outstanding bursts, double-buffered tile memories | AXI formal properties re-proven; ≥ 32 B/cycle in HDL-SIM |
| A5 | VZX-H v2: QMV / DMA / WAIT / LOOP ops, 48-bit external addresses (v1 still decodable) | full OLMoE layer program in HDL-SIM bit-exact vs C runtime |
| A6 | Mesh with 2 virtual channels | request/response traffic deadlock-free (formal + random tests) |
| A7 | MXFP4 / FP8 decode front-end to the int8 MAC, BF16 activations | bit-exact vs `VZ_DT_MXFP4` CPU kernel |
| A8 | ASIC preparation: SRAM macros, DFT, UPF, CDC | needs PDK / memory compiler (B7) |

Status (docs/REPORT_ARCHITECTURE_COMPLETION.md): A1 DONE · A2 PARTIAL (K/V still resident) · A3 NOT DONE · A4 PARTIAL (outstanding bursts done + proven; 32-bit DMA, < 32 B/cycle) · A5 DONE · A6 PARTIAL (no formal, not wired) · A7 PARTIAL (decoder exhaustive, not wired) · A8 BLOCKED (B7).

## Software (here, no hardware)
| # | Step | Gate |
|---|---|---|
| S1 | Batched decoding across KV sessions (several requests per `VQMV`) | throughput > sequential with identical outputs — **PASS**: bit-identical logits; 2.2× / 1.8× / 1.3× tok/s on Qwen / OLMo / OLMoE (CPU, results/s1/) |
| S2 | Expert-parallel execution in the simulator (fixes OLMoE +26%) | OLMoE error ≤ 15% without fitting to model results |
| S3 | MXFP4 import + kernel + `VQMV` dtype | bit-exact dequantisation vs reference; kernel speed — **dequant PASS** (all 16 codes × 256 scales); kernel measured 1.25–1.4× slower than Q4G64 (results/s3/); real MXFP4 checkpoint not available |
| S4 | Linear attention (state update / scan), MLA + latent KV, sparse attention instruction, sigmoid/shared-expert routing | unit tests vs numpy references |
| S5 | Kimi K3.1 Pro adapter + VOID LANG program | acceptance test docs/MODEL_SUPPORT.md §3 (needs B3 for the weights) |
| S6 | Multi-device runtime (expert / layer placement over devices), network serving front end | 2-process test bit-exact vs single process |
| S7 | Further 4-bit quality (clipping search, error feedback) | ppl gap to Q8 halved at the same kernel cost — **PASS** (GPTQ-style error feedback: 29.5% of the Q4 gap on held-out OLMoE data, same format/kernel; not better than phase-17 AW at 27.9%; docs/S7_QUANTIZATION.md) |
| S8 | Coverage-guided fuzzing, ThreadSanitizer | 0 crashes in 10⁶ executions; 0 TSan reports — **fuzzing PASS** (10⁶ per loader, 0 crashes after 3 VZX fixes); **TSan PARTIAL** (1 race found and fixed, then 0 on 5 suites; the 2 real-model streaming suites were killed by memory under TSan) |
