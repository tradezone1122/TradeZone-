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

### 1a. Changes of the Chief-Architect phase (2026-12-04) relevant to a board
| Item | State | Note |
|---|---|---|
| Whole models on `vz_engine2` | HDL-SIM PASS: Qwen2.5-0.5B (24 layers) and OLMoE-1B-7B (16 layers) token by token (`docs/VOID_ZERO_FULL_MODEL_ENGINE.md`) | a board run would execute the same VZX-H programs; the host steps per token are argmax + writing one token id and one RoPE row |
| Weight port width | `QWDW = 512` (64-byte beats) reaches ≥ 32 B / cycle on QMV in HDL-SIM | matches a 512-bit AXI port of typical DDR4 / HBM controller IP; the real sustained rate depends on that controller (**not measured**) |
| Outstanding requests | `QOUTS = 8` hides a 100-cycle testbench latency | real DRAM / HBM latency and bank behaviour **not modelled** |
| External memory size | OLMoE needs 3.9 GB of weights + 0.42 GB (two AXI ports, each < 4 GiB) | board needs ≥ 8 GB attached DRAM / HBM for OLMoE-1B-7B; Qwen2.5-0.5B needs 0.82 GB |
| Data memory | Qwen 2^19 words (2 MB), OLMoE 2^22 words (16 MB: F32 routers + KV) | 16 MB of on-chip RAM is beyond BRAM / URAM of mid-size FPGAs: OLMoE on a board would need the routers / KV moved to external memory (DMA-fed, as A2 does for attention) — design work, **not done** |
| New units not yet synthesised | `vz_qmv_unit` with `WDW = 512`, `vz_moe` with `FSIG = 1` (42-stage fp pipeline), `vz_vpu_simd` with `FP = 1`, engine2 with the second VPU read port | **no SYNTH-EST yet** for these configurations; the FSIG pipeline is expected to be large (≈ 20 fp multiply / add units) |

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

## 5. Update 2026-12-04 (Q4): engine2 board wrapper
* Step 5 of §4 is now written and verified in **HDL-SIM**: `rtl/vz_engine2_axi.sv` (AXI4-Lite control, two AXI4
  masters with 64-bit board addresses, interrupt). `tests/test_fpga_board_engine2.py`: full program bit-exact through
  AXI-Lite only, default build 3,372 cycles and all-options build (`QWDW 512, QMW 8, QOUTS 8, MFS 1, VFP 1, DDW 256`)
  2,738 cycles (simulation cycles, no clock); errors reported in STATUS; a host write while busy is refused (SLVERR).
* §3 correction: `vz_fmul_pipe` is now wired into the VPU behind `VFP = 1` (bit-identical; +4 cycles per FMUL).
* Wide general DMA (`vz_dma_w`, `DDW` up to 512) is formally proven for AXI protocol rules + local bounds (k-induction,
  64- and 256-bit, REPORT_FORMAL_VERIFICATION.md); the QMV unit's AXI master is proven too.
* Flow files: `fpga/sources_engine2.f`, `fpga/vivado/build_engine2.tcl.template`,
  `fpga/constraints/vz_engine2_axi.xdc.template` (NEVER RUN); board / memory / toolchain requirements in
  `docs/H1_BOARD_REQUIREMENTS.md` §6.
* Resource figures remain Yosys SYNTH-EST at small parameters (`results/a_items/synth_summary.json`); full-size
  figures and any frequency need vendor synthesis (B2) — **no FPGA performance is claimed**.
* Readiness: RTL + wrapper + scripts ready for a first out-of-context vendor synthesis; blocked on B1 (board) / B2
  (vendor tools, licence decision).

## 6. Update 2026-12-04 (Q phase, later): what changed for a board, and the synthesis-estimate failure
* **Whole-engine SYNTH-EST: FAILED (tool memory).** `vz_engine2_axi` with small engine parameters (L 2, AW 10, DMAX 16,
  IAW 6, QACT_AW 3, DDW 256) was attempted 3 times: once at those parameters (6 GB limit), then with the QMV buffers
  also reduced (BANK_AW 6, OUT_AW 3) at 5 GB and 7.5 GB. Every run aborted with std::bad_alloc; the logged runs
  stop in Yosys `memory_libmap`, ≈ 200 s in — `results/a_items/hdl/synth_xcup_vz_engine2_axi_small.log`. The per-unit estimates of §2 /
  `results/a_items/synth_summary.json` (QMV unit, VPU, MoE, DMA) stand; a whole-engine figure needs vendor
  synthesis (B1 / B2) or a machine with more memory. **No whole-engine LUT / FF / BRAM number is claimed.**
* Multi-engine top (`rtl/vz_multi_engine2.sv`, `docs/VOID_ZERO_MULTI_ENGINE.md`): HDL-SIM only. Each engine exposes its
  own AXI weight / data masters, so a board can give each engine its own memory channel (HBM pseudo-channels) or share
  one through an interconnect. The host port is a mesh port; a board-level bridge (AXI-Lite / PCIe → mesh) is not
  written. On a single mid-range FPGA one engine2 (`vz_engine2_axi.sv`) remains the first target.
* OLMo-1B joins Qwen2.5-0.5B and OLMoE-1B-7B as a whole-model HDL-SIM reference (`results/full_model/olmo_1b_engine.json`)
  for the first board run's bit-for-bit comparison.
* Unchanged: the flow templates are NEVER RUN; no FPGA performance, frequency, power or resource figure for the whole
  engine is claimed.

### 6a. Readiness assessment (honest)
| Area | State |
|---|---|
| RTL of one engine (sequencer, SIMD VPU, QMV, attention, MoE, DMA) | complete for the supported models; bit-exact in HDL-SIM on 3 whole models |
| Board wrapper (AXI-Lite + 2 × AXI4, 64-bit addresses, IRQ) | written, HDL-SIM tested through AXI-Lite only |
| Formal coverage of the board-facing logic | AXI masters of DMA (64 / 256-bit) and QMV PROVEN; sequencer PROVEN; wrapper's AXI-Lite slave: simulation only |
| Synthesis | per-unit Yosys estimates only; whole engine: tool out of memory here |
| Constraints / build scripts | templates with explicit placeholders (clock, pins, memory part) — need B2 |
| P&R, timing closure, frequency, bitstream, board run | **BLOCKED** (B1 board + vendor tools, B2 documents, D1 board class) |
| Software side | VZ_BK_FPGA backend exists with a MOCK device; real driver needs the board |
