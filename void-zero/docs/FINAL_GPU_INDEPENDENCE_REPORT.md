# VOID ZERO — FINAL GPU-INDEPENDENCE REPORT

**Objective (unchanged): an independent AI compute architecture that does not depend on NVIDIA GPUs or conventional
graphics cards.** No GPU was bought or used. CPU AMX is a feature of the Xeon this VM runs on; it is **not** counted
as evidence of VOID hardware acceleration anywhere in this report.

## 1. Short answer
* **Without a GPU, today:** complete language models run end-to-end through VOID ZERO's own stack — VOID LANG →
  compiler → VOID ISA (VZX) → runtime → kernels — on a general-purpose CPU, for 3 real models (Qwen2.5-0.5B, OLMo-1B,
  OLMoE-1B-7B), bit-exact against the engine and checked against PyTorch. No GPU is involved at any point. This is
  **software GPU independence on a CPU**, which is COMPLETE for those models.
* **On VOID hardware: BLOCKED.** No VOID chip and no FPGA exists. What exists is the RTL of the operation that
  dominates inference (the 4-bit matrix-vector product, now with its fp32 epilogue), verified bit-exactly in HDL
  simulation on real model weights. **GPU independence on VOID hardware is not demonstrated** and is not claimed.

## 2. Where the work is (MEASURED on this CPU, `results/final/op_share.json`)
Decode, 16 tokens, VOID runtime (CPU reference backend):
| Model | `VQMV` share of instruction time | `VQMV` share of weight bytes read | Rest |
|---|---|---|---|
| Qwen2.5-0.5B | 94.8% | 99.9% | attention 1.7%, element-wise 2.2%, bias 0.3%, norms/RoPE 0.8% |
| OLMo-1B q4mix | 94.9% | ≈ 100% | attention 2.4%, element-wise 1.3%, KV writes 0.6%, norms/RoPE/clip 0.7% |
| OLMoE-1B-7B | 32.9% + **63.2% expert dispatch (`VDSP`, whose body is the experts' `VQMV` + `VMAP`)** = 96.1% | 99.9% | attention 2.3%, norms/RoPE/KV 1.3%, router 0.1% |
So a hardware unit that executes `VQMV` at memory speed covers ~95% of the time (94.8–96.1%) and ~100% of the bytes; the
remaining instructions (attention, norms, element-wise, routing) are small but **must** also run on the device, or
every token round-trips to a host.

## 3. Requirement-by-requirement status
| Requirement | Exists | Status | Evidence | Missing |
|---|---|---|---|---|
| Independent compute units (matrix) | QMV lane + 4-lane tile, multiplier-free INT4×INT8, on-tile fp32 epilogue | **PARTIAL** (RTL, HDL simulation) | bit-exact on OLMoE wq / wo / expert matrices; 1027–1028 cycles for 1024 ideal | Q8/F32 lanes; timing closure; silicon/FPGA |
| Matrix multiplication units | as above, 256 MAC/cycle/tile | **PARTIAL** | `docs/HARDWARE_DESIGN.md` | batched (T > 1) mode, MXFP4 |
| Vector processing (NORM, MAP, ROPE, softmax) | CPU only | **NOT IMPLEMENTED** in hardware | — | vector unit RTL |
| Attention | CPU only (paged KV) | **NOT IMPLEMENTED** in hardware | — | attention unit / KV banks |
| Memory bandwidth | design: weights resident next to compute (near-bank); RTL: on-chip SRAM banks, conflict-free | **PARTIAL** | simulator: decode is 91–98% weight-bandwidth bound (docs/PHASE11) | HBM/DDR controller, real bandwidth measurement (BLOCKED) |
| Data movement | ring NoC, network interface, host DMA port; on-tile reduction | **PARTIAL** | cluster bit-exact through the NoC; finding: one host port = 25× compute time | DMA engine, resident weights, mesh, multiple ports |
| Compute tile architecture | tile = lanes + banks + decoder/FSM + errors + counters + epilogue | **PARTIAL** | 9 RTL tests | VZX sequencer in hardware |
| Distributed memory | per-tile banks; software: experts over banks of an emulated NDP device | **PARTIAL** (single device) | test_ndp | multi-device memory |
| Parallel execution | software: OpenMP, expert-parallel; hardware: lanes and tiles in lock-step / in parallel | **COMPLETE** (software) / **PARTIAL** (RTL) | test_void_parallel, test_rtl cluster | — |
| Power efficiency | none measured | **BLOCKED** | no power counters, no RTL power model | hardware + vendor power tools |
| Hardware scalability | parameterised lanes/tiles, ring NoC; simulator design space | **PARTIAL** | simulator only | measured on hardware (BLOCKED) |

## 4. What is still required to execute AI workloads without NVIDIA GPUs on VOID hardware
1. **FPGA bring-up of the tile** (BLOCKED: board + vendor tools). Gate: bit-exact `VQMV` on the board, measured
   bytes/s and tokens/s through a `VZ_BK_FPGA` backend.
2. **Resident weights + a real memory controller** (HBM/DDR) so weights do not cross a host port per token.
3. **Vector + attention units** (or a small control core) so a whole transformer layer runs on the device.
4. **A VZX sequencer** (instruction fetch/decode in hardware) instead of host-issued QMV commands.
5. **Measurement** of throughput and energy on that hardware, then the NVIDIA comparison (needs a GPU machine to
   measure the reference; the harness exists and refuses to fabricate numbers).

## 5. HOW CLOSE IS VOID ZERO TO BECOMING A REAL, GPU-INDEPENDENT AI COMPUTE ARCHITECTURE?
Evidence ladder (each level needs the one before):
| Level | Meaning | Status | Evidence |
|---|---|---|---|
| 0 | Models run without a GPU on VOID's own software stack | **REACHED** (3 models, CPU) | bit-exact programs, regression suite |
| 1 | Hardware-neutral ISA + runtime + backend interface | **REACHED** | 13 opcodes, validation, CPU + emulated NDP backends, FPGA refuses honestly |
| 2 | Architecture model (cycle simulator) checked against something real | **PARTIAL** | vs this CPU: −7% / +4% / +26% (OLMoE expert parallelism not modelled); never checked against VOID hardware |
| 3 | RTL of the dominant operation, verified | **REACHED for `VQMV` (Q4) incl. epilogue**, HDL simulation only | bit-exact on real OLMoE weights; synthesis estimates, no timing |
| 4 | RTL of a complete layer (all instruction classes) | **NOT REACHED** | vector/attention/router units, sequencer, memory controller missing |
| 5 | FPGA prototype running a model | **NOT STARTED — BLOCKED** | no board / tools |
| 6 | Measured advantage (speed, energy) vs GPUs | **NOT STARTED — BLOCKED** | needs level 5 + GPU measurement |
| 7 | Custom silicon | **NOT STARTED** | needs team, PDK, tape-out, funding |

**Honest summary:** VOID ZERO is a complete, verified *software* architecture that already runs real models without
any GPU, plus a verified RTL prototype of the one operation that accounts for ~95% of decode time on these models. It is **not yet
hardware**: nothing has run on an FPGA or a chip, no hardware speed or energy has been measured, and the remaining
~5% of operations, the memory controller, the instruction sequencer and all physical implementation work
are still missing. The next milestone that would change this answer is level 5 — the tile running `VQMV` on an FPGA
board with measured throughput — which requires hardware the owner has to decide on. No percentage of completion is
given because the remaining levels are not comparable units of work.
