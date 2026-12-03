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
| `rtl/vz_q8_lane.sv` (H2) | 52 | Q8 lane: 64 × (u8 code × int8), bit-plane | yes (27.5 k cells) | 300 groups exact incl. 100 real OLMoE Q8; **formal** per element | clean |
| `rtl/vz_fp32_lane.sv` (H2) | 74 | fp32 dot lane (router, small matrices) | NE 4: synthesis **FAILED (Yosys out of memory, up to 12.8 GB)**; NE 1 / 2: 1.8 k / 3.5 k cells | bit-exact vs model, real OLMoE router rows | clean |
| `rtl/vz_vpu.sv` + `vz_vpu_ucode.svh` (H3) | 213 + 302 | microcoded scalar fp32 vector unit, 16 ops | yes (6.6 k cells, 3 BRAM36, 2 DSP at AW 10) | all ops + errors bit-exact; ≤ 1.3 ulp | clean |
| `rtl/vz_attn.sv` (H4) | 81 | attention head engine (drives the VPU) | inside `vz_engine` | bit-exact; rel 1.7e-7 vs f64 | clean |
| `rtl/vz_moe.sv` (H5) | 182 | MoE routing (softmax / sigmoid + bias, top-k E ≤ 1024, k ≤ 31) + combine | inside `vz_engine` | bit-exact; Kimi geometry 896/16 | clean |
| `rtl/vz_engine.sv` (H6) | 170 | VZX-H sequencer (VPU / ATT / ROUTE / COMB / NORM) | yes (6.3 k cells) | programs bit-exact; real VZX vs C runtime | clean |
| `rtl/vz_dma.sv` (H7) | 194 | AXI4 master DMA, 4 KB rule, error reporting | yes (1.4 k cells) | random-latency slave, 0 violations; **formal** AXI properties | clean |
| `rtl/vz_mesh_router.sv`, `vz_mesh.sv` (H8) | 125 + 71 | 2-D mesh NoC, XY routing | yes (router 5.3 k cells) | 2×2..4×4 traffic; **formal** ×6 positions | clean |
| `rtl/formal/*` (H9) | — | Yosys SAT k-induction proofs | — | results/h9/ | — |
| `rtl/tb/*.sv` | 10 testbenches | lane, fp, tile, tile EPI, cluster, VPU, lanes, engine, DMA, mesh | — | `tests/test_rtl.py` (9) + `tests/test_rtl_engine.py` (11) | — |
Synthesis numbers: Yosys 0.33 `synth_xilinx -family xcup`, pre-placement cell counts, **no timing / Fmax**.
Raw: `results/phase17/hdl/`, `results/final/hdl/`.

## 2. Checklist requested by the audit (updated after H2–H9)
| Question | Answer | Status |
|---|---|---|
| A complete Compute Tile? | Q4 tile end to end with epilogue; Q8 and FP32 lanes exist as units but are not yet wired into a tile variant; vector / attention / routing live in the separate VPU-based engine | **PARTIAL** |
| Working processing units? | Q4 / Q8 / FP32 lanes, VPU, attention, MoE: bit-exact in HDL simulation | **COMPLETE in HDL simulation** (not hardware) |
| Memory controllers? | On-chip banks: yes. AXI4 DMA master: yes (H7, formal). DRAM/HBM controller: vendor IP, not written | **PARTIAL** |
| Interconnect? | Ring (phase 17) + 2-D mesh with XY routing (H8, formal) | **PARTIAL** (no virtual channels) |
| Instruction execution? | VZX-H sequencer runs VPU / ATT / ROUTE / COMB / NORM programs; real VZX programs translate and match the C runtime. It does not yet drive QMV tiles or DMA | **PARTIAL** |
| Testbenches? | 10 self-checking testbenches, real model data | **COMPLETE** |
| Formal? | mesh router (6 positions), DMA AXI properties, Q4 / Q8 lanes per-element equivalence | **PARTIAL** (VPU / engine simulation only) |
| Synthesis-ready modules? | all except the FP32 lane (Yosys out of memory) synthesise; lint clean | **PARTIAL** (estimates only) |
| FPGA-ready implementation? | as before + new units; no board top, no vendor-tool run, no timing closure | **BLOCKED** (B1, B2) |
| Scalable to a multi-unit ASIC? | see docs/ARCHITECTURE_REVIEW.md: scalar VPU, sequential top-k, 16-bit VZX-H addresses, 32-bit DMA, single-cycle fp are the open items (roadmap A1–A8) | **NOT YET** |

## 3. Every missing hardware component
| Missing | Why it matters | Status |
|---|---|---|
| Pipelined fp32 epilogue (timing) | combinational fp add in a feedback loop limits clock frequency | **DONE (H1.1)**, RTL simulation |
| Epilogue through the NoC (meta packets in `vz_tile_node`) | the cluster still returns group results | **DONE (H1.2)**, RTL simulation |
| Q8 / F32 matrix lanes; MXFP4 lane | Q8 heads/embeddings; Kimi K3.1 Pro uses MXFP4 | Q8 + FP32 **DONE (H2)**, HDL sim; MXFP4 NOT IMPLEMENTED (A7) |
| Batched (T > 1) mode in RTL | prefill and multi-request batching (software batching S1 is done on the CPU) | NOT IMPLEMENTED |
| Vector unit (RMSNorm/LayerNorm, SiLU·mul, add, RoPE, softmax) | ~2–4% of time but required on-device | **DONE (H3)** scalar VPU (RoPE: not yet); SIMD = A1 |
| Attention unit + KV banks | 1.7–2.4% of decode time today, grows with context | **DONE (H4)** functional, ~11.5 cycles per n·D (A2) |
| Router (top-k) unit | MoE | **DONE (H5)**, sequential top-k (A3) |
| VZX sequencer / control core | run programs without host issue per command | **PARTIAL (H6)**: no QMV / DMA ops (A5) |
| External memory controller (HBM/DDR) + DMA engine | weights must stay resident near compute (cluster finding: host port = 25× compute time) | DMA **DONE (H7)** 32-bit; controller = vendor IP (B1) |
| Mesh NoC, multiple host/DMA ports | scaling beyond a few tiles | mesh **DONE (H8)**; VCs (A6) |
| Clocking, reset, IO, constraints for a board | FPGA bring-up | generic wrapper + templates done; board top needs a chosen board |
| Place & route, timing closure, bitstream | FPGA | BLOCKED (board + vendor tools) |
| Power model / measurement | energy per token | BLOCKED |
| Formal verification, coverage closure | sign-off quality | **PARTIAL (H9)**; coverage closure not done |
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
