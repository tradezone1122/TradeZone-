# VOID ZERO — FPGA flow templates (H1.5)

**Status: TEMPLATES ONLY — never run. No bitstream, no place & route, no timing result exists.** Running them needs
an FPGA board and the vendor tools (docs/FINAL_BLOCKERS.md B1) and a board choice (docs/H1_BOARD_REQUIREMENTS.md,
B2). Nothing here is tied to a specific board: every board-specific value is a `@@NAME@@` field.

| File | Purpose |
|---|---|
| `sources.f` | the RTL of the board-level design (`vz_axi_tile` + tile + epilogue), one file per line, relative to `rtl/` |
| `constraints/vz_axi_tile.xdc.template` | AMD/Xilinx constraints: clock, reset, I/O-standard placeholders |
| `constraints/vz_axi_tile.sdc.template` | Intel / generic SDC constraints: clock, reset |
| `vivado/build.tcl.template` | Vivado non-project flow: synth → opt → place → route → reports → bitstream |
| `quartus/build.tcl.template` | Quartus flow skeleton |
| `check_templates.py` | static check (run by `tests/test_fpga_flow.py`): sources exist, placeholders listed, no stale file names |

What a board-specific top must add around `rtl/vz_axi_tile.sv` (the wrapper is vendor-neutral):
1. clock generation (PLL/MMCM) for `aclk` and a reset synchroniser releasing `aresetn` synchronously;
2. the host link: a PCIe DMA IP (or an embedded CPU's AXI interconnect) driving the AXI4-Lite port (registers) and the
   two AXI4-Stream ports (load: tdata 512 bit + tuser 18 bit; results: 32 bit + tlast); data-width converters if the
   DMA streams are narrower;
3. `irq` routed to the host interrupt (MSI/MSI-X via the DMA IP);
4. later (roadmap step 4): an external-memory controller (HBM / DDR4) feeding the load stream from resident weights.

Flow (once a board and tools exist):
```
cp constraints/vz_axi_tile.xdc.template build/vz.xdc            # fill every @@...@@
vivado -mode batch -source vivado/build.tcl.template -tclargs <part> <top> build/vz.xdc build/
```
Acceptance (H1.5 gate, docs/FINAL_ROADMAP.md): timing met at a stated clock (report_timing_summary WNS ≥ 0) — only a
real tool report may be quoted; the Yosys numbers in results/ are ESTIMATES without timing.

## engine2 (Q4, 2026-12-04)
* `sources_engine2.f` — dependency-ordered sources of the engine2 board wrapper (`rtl/vz_engine2_axi.sv` last).
* `vivado/build_engine2.tcl.template` — Vivado non-project synth / place / route / bitstream TEMPLATE, NEVER RUN.
* `constraints/vz_engine2_axi.xdc.template` — clock / reset / IP-constraint placeholders, NOT VALIDATED.
* Interfaces, register map, memory sizes and toolchain: `docs/H1_BOARD_REQUIREMENTS.md` §6.
* HDL-SIM verification of the wrapper: `tests/test_fpga_board_engine2.py`; static template check: `check_templates.py`.
