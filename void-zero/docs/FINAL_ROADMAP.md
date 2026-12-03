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
| H1.7 | Recalibrate the simulator's FPGA preset with H1.6 | B1 | error ≤ 20% or the model is changed |

## After H1
| # | Step | Needs | Gate |
|---|---|---|---|
| 2 | Q8 lane, vector unit (NORM / MAP / ROPE / softmax), router; whole `VDSP` of one expert in HDL simulation | here | outputs vs engine within documented float tolerance |
| 3 | Attention unit + KV banks; VZX sequencer (control core) | here | a full OLMoE layer in HDL simulation, bit-exact vs a reference model |
| 4 | External memory controller + DMA engine, resident weights, mesh NoC | here (RTL) + B1 (run) | bytes/token and tokens/s on the board |
| 5 | Whole model on the FPGA prototype | B1 | tokens/s, ppl identical to the CPU path |
| 6 | Energy per token | B5 | J/token measured |
| 7 | NVIDIA comparison, levels 1–5 of docs/14 | B4 + step 5 | docs/14 rules; no claim before this |
| 8 | Silicon | B7 | — |

## Software (here, no hardware)
| # | Step | Gate |
|---|---|---|
| S1 | Batched decoding across KV sessions (several requests per `VQMV`) | throughput > sequential with identical outputs — **PASS**: bit-identical logits; 2.2× / 1.8× / 1.3× tok/s on Qwen / OLMo / OLMoE (CPU, results/s1/) |
| S2 | Expert-parallel execution in the simulator (fixes OLMoE +26%) | OLMoE error ≤ 15% without fitting to model results |
| S3 | MXFP4 import + kernel + `VQMV` dtype | bit-exact dequantisation vs reference; kernel speed — **dequant PASS** (all 16 codes × 256 scales); kernel measured 1.25–1.4× slower than Q4G64 (results/s3/); real MXFP4 checkpoint not available |
| S4 | Linear attention (state update / scan), MLA + latent KV, sparse attention instruction, sigmoid/shared-expert routing | unit tests vs numpy references |
| S5 | Kimi K3.1 Pro adapter + VOID LANG program | acceptance test docs/MODEL_SUPPORT.md §3 (needs B3 for the weights) |
| S6 | Multi-device runtime (expert / layer placement over devices), network serving front end | 2-process test bit-exact vs single process |
| S7 | Further 4-bit quality (clipping search, error feedback) | ppl gap to Q8 halved at the same kernel cost |
| S8 | Coverage-guided fuzzing, ThreadSanitizer | 0 crashes in 10⁶ executions; 0 TSan reports — **fuzzing PASS** (10⁶ per loader, 0 crashes after 3 VZX fixes); **TSan PARTIAL** (1 race found and fixed, then 0 on 5 suites; the 2 real-model streaming suites were killed by memory under TSan) |
