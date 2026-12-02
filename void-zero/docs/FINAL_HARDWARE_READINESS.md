# VOID ZERO — FINAL HARDWARE READINESS

Three separate things are reported separately and never mixed:
* **Software simulation** — the cycle-aware simulator (`tools/void_sim`) and the emulated NDP device (a CPU process).
* **Synthesizable RTL** — SystemVerilog in `rtl/`, run in an HDL simulator (Icarus Verilog), linted (Verilator),
  synthesised for resource **estimates** (Yosys). **Not hardware.**
* **Physical hardware** — FPGA bitstream or silicon. **None exists.**

## 1. Inventory of the actual RTL (inspected file by file)
| File | Lines | Block | Synthesizable | Verified (HDL simulation) | Lint |
|---|---|---|---|---|---|
| `rtl/vz_qmv_lane.sv` | 59 | QMV lane: 64 × (INT4 code × INT8) per cycle, bit-plane adder trees, no multipliers | yes (7.9 k LUT, 0 DSP) | extremes, random, real weights | clean |
| `rtl/vz_fp32.svh` | 111 | fp32 mul/add (RNE, FTZ), f16→f32, int→f32 | yes (mul ~380 cells, add ~1.35 k cells) | 28 142 vectors bit-exact vs numpy | clean |
| `rtl/vz_epi_lane.sv` | 28 | epilogue datapath of one lane | yes (3.1 k LUT, 128 FF, 6 DSP) | via tile EPI = 1 | clean |
| `rtl/vz_tile.sv` | 264 | compute tile: 4 lanes, 4 conflict-free weight banks, activation buffer, result buffers, command decoder + FSM, 7 error codes, cycle counter, optional epilogue | yes (EPI = 0: 31.9 k LUT, 120 BRAM36; EPI = 1: 44.5 k LUT, 124 BRAM36, 25 DSP) | random ×4 sizes, real OLMoE wq/wo (EPI 0 and 1), 10/10 error checks each | clean |
| `rtl/vz_noc_ring.sv` | 44 | unidirectional ring NoC, 556-bit flits, deflection, no loss | yes (11.1 k LUT for 5 nodes) | through the cluster | clean |
| `rtl/vz_tile_node.sv` | 104 | network interface (WR_BANK, WR_ACT, CMD, RDBK, DONE, RESULT; drops unknown packets) | yes | through the cluster | clean |
| `rtl/vz_cluster.sv` | 40 | 4 tiles + host port on the ring | estimate only (sum of blocks: ~139 k LUT, 480 BRAM36); flat synthesis needs > 15 GB | real OLMoE expert 12 w_up / w_down, random | clean |
| `rtl/tb/*.sv` | 5 testbenches | lane, fp, tile, tile EPI, cluster | — | `tests/test_rtl.py` (9 tests) | — |
Synthesis numbers: Yosys 0.33 `synth_xilinx -family xcup`, pre-placement cell counts, **no timing / Fmax**.
Raw: `results/phase17/hdl/`, `results/final/hdl/`.

## 2. Checklist requested by the audit
| Question | Answer | Status |
|---|---|---|
| A complete Compute Tile? | The tile executes the 4-bit matrix-vector product end to end, now including scales, mins and group reduction (one fp32 per row). It does **not** execute Q8/F32 matrices, vector ops, attention or routing. | **PARTIAL** |
| Working processing units? | QMV lanes + epilogue lanes, bit-exact on real OLMoE weights in HDL simulation | **COMPLETE** (for Q4 `VQMV`, simulation only) |
| Memory controllers? | On-chip SRAM banks with a conflict-free layout and bounds checks: yes. External DRAM/HBM controller, DMA engine: **no** | **NOT IMPLEMENTED** (external) |
| Interconnect? | Ring NoC + network interface + 4-tile cluster, bit-exact through the NoC, incl. epilogue metadata packets (H1.2). Mesh, multiple host ports: no | **PARTIAL** |
| Instruction execution? | The tile executes QMV **commands** (NOP / QMV / CLRERR) with error handling; **VZX programs are not decoded in hardware** (no sequencer) | **PARTIAL** |
| Testbenches? | 5 self-checking testbenches, driven by real model data, in the regression | **COMPLETE** |
| Synthesis-ready modules? | Every module synthesises with Yosys; lint clean with Verilator `-Wall` | **COMPLETE** (estimates only) |
| FPGA-ready implementation? | Pipelined epilogue (H1.1, register path 32 vs 124 cells — logic depth, not timing); generic AXI4-Lite/Stream wrapper `vz_axi_tile` (H1.3); constraint / Vivado / Quartus **templates** never run (H1.5); runtime backend code against a MOCK device (H1.6). No board top, no vendor-tool run, no timing closure | **BLOCKED** (board + vendor tools) |

## 3. Every missing hardware component
| Missing | Why it matters | Status |
|---|---|---|
| Pipelined fp32 epilogue (timing) | combinational fp add in a feedback loop limits clock frequency | **DONE (H1.1)**, RTL simulation |
| Epilogue through the NoC (meta packets in `vz_tile_node`) | the cluster still returns group results | **DONE (H1.2)**, RTL simulation |
| Q8 / F32 matrix lanes; MXFP4 lane | Q8 heads/embeddings; Kimi K3.1 Pro uses MXFP4 | NOT IMPLEMENTED |
| Batched (T > 1) mode in RTL | prefill and multi-request batching (software batching S1 is done on the CPU) | NOT IMPLEMENTED |
| Vector unit (RMSNorm/LayerNorm, SiLU·mul, add, RoPE, softmax) | ~2–4% of time but required on-device | NOT IMPLEMENTED |
| Attention unit + KV banks | 1.7–2.4% of decode time today, grows with context | NOT IMPLEMENTED |
| Router (top-k) unit | MoE | NOT IMPLEMENTED |
| VZX sequencer / control core | run programs without host issue per command | NOT IMPLEMENTED |
| External memory controller (HBM/DDR) + DMA engine | weights must stay resident near compute (cluster finding: host port = 25× compute time) | NOT IMPLEMENTED |
| Mesh NoC, multiple host/DMA ports | scaling beyond a few tiles | NOT IMPLEMENTED |
| Clocking, reset, IO, constraints for a board | FPGA bring-up | generic wrapper + templates done; board top needs a chosen board |
| Place & route, timing closure, bitstream | FPGA | BLOCKED (board + vendor tools) |
| Power model / measurement | energy per token | BLOCKED |
| Formal verification, coverage closure | sign-off quality | NOT IMPLEMENTED |
| Silicon (PDK, physical design, tape-out) | a VOID processor | NOT IMPLEMENTED (team, funding) |

## 4. Exact next milestone toward a physical VOID ZERO processor
**Milestone H1 — "one VOID tile computing a real model matrix on an FPGA board".**
1. (here, no hardware) pipeline the fp32 epilogue (2–3 stages, accumulation loop interleaved over rows) and re-run
   the bit-exact tests; add the scale/min packet type to `vz_tile_node`; add a board wrapper (clock, reset, a host
   interface such as PCIe/AXI DMA) with a constraints file.
2. (needs the owner's decision: an FPGA board with HBM or DDR4 + the vendor tool) place & route, timing closure,
   bitstream.
3. Implement `VZ_BK_FPGA` in the runtime (capability bit `VQMV`), offload `VQMV` of OLMoE layer 3 to the board.
4. Gate: outputs bit-exact with `tools/vz_hdl.py epilogue_ref`; measured cycles/row vs the HDL simulation
   (1028 cycles / 128 rows / tile); measured bytes/s; the simulator's FPGA preset recalibrated (error ≤ 20% or the
   model is changed).
Until step 2 happens, every hardware number in this project remains SIMULATED or HDL SIMULATION.
