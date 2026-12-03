# VOID ZERO — Hardware Readiness

**Bottom line:** VOID ZERO's hardware exists as RTL that is simulated (HDL-SIM), partly formally proved (FORMAL) and
resource-estimated (SYNTH-EST). **Nothing has run on an FPGA or as an ASIC**, there is no timing report, and no clock
frequency, power or hardware throughput is claimed. Details per tier: `docs/REPORT_FPGA_READINESS.md`,
`docs/REPORT_ASIC_READINESS.md`, `docs/REPORT_FORMAL_VERIFICATION.md` (all kept; this file is the summary).

## 1. Readiness level per tier

Scale used here: **0** none · **1** designed on paper · **2** built, unit-tested · **3** integrated and tested end to
end in that tier · **4** verified against an independent reference with documented limits · **5** demonstrated on
the real target.

| Tier | Level | What is true | What is missing |
|---|---|---|---|
| CPU (C runtime, measured) | **4** | full OLMoE-1B-7B, OLMo, Qwen2.5-0.5B run from VOID LANG; outputs compared with reference implementations | — (performance numbers are this VM's) |
| ARCH-SIM | **3** | cycle / bandwidth simulator calibrated from measured kernels; expert-parallel and multi-device models | not validated against hardware (none exists) |
| HDL-SIM | **4** | engine2 runs one OLMoE layer generated from VOID LANG, bit-exact vs the device model, rel ≈ 1e-7 vs the CPU runtime, under AXI latency up to 100 cycles; units tested exhaustively or randomly | full model (embedding, 16 layers, LM head) not run on the engine; one tile only |
| FORMAL | **3** | k-induction proofs for the sequencer, DMA (2 units), VPU control, lanes (compositional), mesh routers, VC router, MX lane (results: `docs/VOID_ZERO_FINAL_REGRESSION.md` §3) | datapath arithmetic of whole units, top-k queue, whole-mesh liveness |
| SYNTH-EST | **2** | Yosys `synth_xilinx -family xcup` cell counts of the units (small parameters where needed) | vendor synthesis, P&R, timing, power — **B1** |
| FPGA | **0–1** | board-level tile top (`vz_axi_tile`), flow templates, MOCK backend | board, tools, wrapper for engine2, memory controller — **B1, B2** |
| ASIC | **0–1** | SRAM inventory, reset / clock audit, UPF sketch (unverified) | PDK, SRAM compiler, DFT / scan, BIST, UPF, CDC / STA sign-off — **B7** |

## 2. Resource estimates (SYNTH-EST, no timing; `results/a_items/synth_summary.json`)

| Unit | Parameters | LUT | FF | DSP | BRAM36 eq. |
|---|---|---|---|---|---|
| `vz_qmv_unit` | LANES 2, BANK_AW 8 | 58,794 | 6,510 | 33 | 10 |
| `vz_vpu_simd` | L 2, AW 8 | 12,167 | 2,302 | 16 | 0 |
| `vz_mx_lane` (new, A7) | one 64-element lane, 2 MX blocks | 9,962 | 478 | 0 | 0 |
| `vz_mesh_router_vc` | 2 VCs, router (1,1) of 3×3 | 7,681 | 2,672 | 0 | 0 |
| `vz_dma_mo` | 4 outstanding | 448 | 360 | 0 | 0 |
| `vz_fmul_pipe` | 3 stages | 182 | 181 | 2 | 0 |
| `vz_fmt_dec` | combinational | 151 | 0 | 0 | 0 |

The MX lane is multiplier-free (bit planes) like the Q4 lane; its LUT count is that of five 32-input masked adder
trees per half. These counts choose a board class, nothing more.

## 3. Known hardware bottleneck (measured in HDL-SIM)

In the OLMoE layer the QMV unit takes ≈ 97 % of the cycles (2,394,800 of 2,452,255 at position 2). Its 256-bit AXI
port delivers 0.49 beats/cycle (15.7 B/cycle). Cause, from the RTL: a pass runs its phases one after another —
fetch codes, fetch meta, compute, write results. Meta arrives 8 entries per beat, but the tile has one write port, so
the AXI port idles 7/8 of the meta phase. There is no double buffering, so fetch and compute never overlap. The fix (a
second tile write port plus double-buffered banks) is item R2 in `docs/VOID_ZERO_REMAINING_WORK.md`. Until then the
A4 gate (≥ 32 B/cycle) is **not met**.

## 4. What the hardware path needs next, in order

1. R2 (QMV overlap), R1 (MXFP4 epilogue), R5 (pipelined fp in the VPU): all can be done here.
2. **B1 / B2:** a board and vendor tools → wrapper for engine2 (AXI-Lite control, DDR / HBM controller for the
   external weight image), P&R, timing at a stated clock, the E2E test on the board compared bit-exactly with HDL-SIM.
3. **B5:** power measurement on that board.
4. **B7:** ASIC resources for anything beyond the readiness inventory.
