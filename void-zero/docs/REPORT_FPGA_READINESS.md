# VOID ZERO — FPGA Readiness Report

**Bottom line: nothing has run on an FPGA.** No bitstream, no place & route and no timing report exists. There is no
board and no vendor tool (Vivado / Quartus) on this machine, and buying either is not allowed (blockers **B1** board +
tools, **B2** board choice, `docs/FINAL_BLOCKERS.md`). The `fpga` backend in the runtime is a **MOCK** that runs the
same register protocol in software; it is never reported as FPGA. Labels below: **SYNTH-EST** = Yosys
`synth_xilinx -family xcup` cell counts, **no place & route, no timing, no frequency**.

## 1. Readiness matrix

| Item | State | Evidence |
|---|---|---|
| Board-level top | `rtl/vz_axi_tile.sv` (AXI4-Lite registers + AXI4-Stream load / result, one tile + epilogue) | HDL-SIM tests (`tests/test_rtl.py`, `tests/test_fpga_backend.py` MOCK) |
| Vendor flow scripts | `fpga/vivado/build.tcl.template`, `fpga/quartus/build.tcl.template` | **TEMPLATES ONLY — never run** |
| Constraints | `fpga/constraints/*.template` with `@@NAME@@` board fields | static check `fpga/check_templates.py` (run by `tests/test_fpga_flow.py`): PASS — checks file lists and placeholders only |
| Board wrapper (PLL, reset synchroniser, PCIe DMA IP, IRQ) | not written (board-specific) | **BLOCKED (B1, B2)** |
| VZX-H v2 engine (`vz_engine2`) on a board | no AXI-Lite / host wrapper for engine2; engine2's data memory is a simulation array | **NOT DONE** |
| External memory (HBM / DDR controller) | the QMV unit and DMA have AXI4 master ports; the testbench memory (`axi_mem_file`, `+LAT`) stands in for DDR/HBM | **BLOCKED (B1)** — needs a vendor memory controller |
| Timing closure | none | **NOT MEASURED** (needs P&R) |
| Clock frequency, power, tokens/s on FPGA | none | **NOT MEASURED** |
| Host driver / runtime backend | `fpga` backend = MOCK (same registers, software) | real driver **BLOCKED** |

## 2. Resource estimates (SYNTH-EST, UltraScale+ family, no timing)

`results/a_items/synth_summary.json` (A-items) and `docs/H1_BOARD_REQUIREMENTS.md` (tile).

| Design | Parameters | LUT | FF | DSP | BRAM36 eq. |
|---|---|---|---|---|---|
| `vz_axi_tile` (board-level top) | full tile | ~46 k | ~7 k | 26 | 128 |
| `vz_qmv_unit` | LANES 2, BANK_AW 8 | 58,794 | 6,510 | 33 | 10 |
| `vz_vpu_simd` | L 2 | 12,167 | 2,302 | 16 | 0 |
| `vz_dma_mo` | OUTS 4 | 448 | 360 | 0 | 0 |
| `vz_fmul_pipe` | 3-stage | 182 | 181 | 2 | 0 |
| `vz_fmt_dec` | combinational | 151 | 0 | 0 | 0 |
| `vz_mesh_router_vc` | 2 VCs, 3×3 position (1,1) | 7,681 | 2,672 | 0 | 0 |

**Area defect found by this estimate (fixed):** the first VC-router synthesis gave **162,486 LUT and 50 DSP** — the round-robin arbiter used a 32-bit `%` and variable multiplied indices, synthesised as dividers and multipliers (the same defect the review had found in the original router). Rewritten with conditional subtracts and constant-index eligibility: 7,681 LUT, 0 DSP, same behaviour (`tests/test_rtl_noc_vc.py` PASS). The 162 k result is kept in git history (commit before the fix).

These are Yosys generic-mapping counts. Vivado's own synthesis usually differs (often fewer LUTs, different DSP
packing). They are good enough to choose a board class (`H1_BOARD_REQUIREMENTS.md` R1: a mid-range UltraScale+ part
for one wrapped tile), **not** to claim a fit or a frequency.

## 3. Design properties that matter for FPGA

- **One clock domain**, synchronous design, no latches (Yosys `check`); the async-reset style is in
  `REPORT_ASIC_READINESS.md`. A board wrapper must add a reset synchroniser.
- Memories are written as inferable arrays (one write port, registered read) so vendor tools can map them to BRAM /
  URAM; this inference was not checked in a vendor tool.
- The fp32 datapath in the VPU is single-cycle per operation (deep combinational paths). `vz_fmul_pipe` (3-stage,
  bit-identical) exists but is not wired in (REPORT_RTL_INTEGRATION.md §4). Expect the VPU to limit frequency until
  pipelined; this is a prediction, **not measured**.
- AXI masters are protocol-checked formally (`vz_dma`, `vz_dma_mo`: stability, 4 KB, length, outstanding bound —
  REPORT_FORMAL_VERIFICATION.md), which lowers the risk at a real interconnect, but no vendor AXI VIP was run.

## 4. Steps to a first board run (all need B1 / B2)

1. Pick a board meeting R1 (`docs/H1_BOARD_REQUIREMENTS.md`), install the vendor tools.
2. Write the board wrapper (PLL, reset sync, PCIe DMA IP → AXI-Lite + AXI-Stream, IRQ); fill the `@@…@@` fields.
3. Run `fpga/vivado/build.tcl.template`; accept only `report_timing_summary` WNS ≥ 0 at a stated clock.
4. Replace the MOCK backend with a driver; re-run the tile tests against the board and compare bit-exactly with
   HDL-SIM.
5. Add an AXI-Lite wrapper for `vz_engine2` and a DDR/HBM controller, then repeat the A5 OLMoE layer on hardware.
