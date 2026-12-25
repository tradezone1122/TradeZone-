# VZP-1 silicon readiness checklist

**Nothing is purchased, ordered or submitted.** A tape-out (an IHP shuttle submission) needs the owner's explicit
approval and is outside this work.

Status words:

- **DONE**: the evidence is in this repository.
- **PARTIAL**: started, with a named gap.
- **OPEN**: not started.
- **BLOCKED**: cannot be done here, with the reason.

Evidence labels: HDL-SIM, FORMAL, SYNTH-EST (Yosys + IHP libs), P&R-EST (OpenROAD, typical corner, no sign-off).

## 1. Function

| # | Item | Status | Evidence |
|---|---|---|---|
| 1.1 | Every block in RTL: CPU, ROM, RAM + ECC, engine, link, JTAG, MBIST, IRQ, timers, UART, resets | DONE | `rtl/vzp1_top.sv`, Verilator lint clean (HDL-SIM) |
| 1.2 | Chip-level E2E: boot → firmware → engine → FPGA weights → results → interrupts, bit-exact, 3 clock ratios | DONE | `tests/test_hw_vzp1_soc.py` (9 tests), `results/vzp1_soc_e2e.json` |
| 1.3 | Fault paths: engine error IRQ, boot ROM errors, watchdog, software reset, debugger reset, MBIST fail, ECC correct | DONE | same suite |
| 1.4 | Timer compare interrupt, UART receive, ECC uncorrectable at chip level, link throttling corner cases | OPEN | listed in `VZP1_VERIFICATION_REPORT.md` |
| 1.5 | Formal: async FIFO, JTAG TAP, engine sequencer (4 build options), QMV unit (incl. DIVW = 4) | DONE | `formal/`, `rtl/formal/run_formal_a.sh` (FORMAL) |
| 1.6 | Gate-level simulation of the synthesised netlist | OPEN | needs the IHP cell Verilog models + about 2 h of simulation |
| 1.7 | RTL ↔ netlist equivalence | OPEN | Yosys `equiv_*` does not scale to 230 k cells; needs a commercial or Kepler-class flow |

## 2. Implementation (IHP SG13G2)

| # | Item | Status | Evidence |
|---|---|---|---|
| 2.1 | Synthesis with the IHP standard cells and SRAM macros | DONE | `tools/synth_vzp1.sh`, `VZP1_AREA_AND_TIMING_REPORT.md` (SYNTH-EST) |
| 2.2 | Floorplan, macro placement, power grid, placement | DONE | `physical/vzp1_pnr.tcl` (P&R-EST) |
| 2.3 | Clock tree, global routing, detailed routing | PARTIAL | CTS done (1,144 hold buffers). Global routing overflows in 3 runs: 2.8 mm 153,965 / 109,285, 3.4 mm 57,108, the rest only inside the macro block. Detailed routing not started. Next: periphery macro floorplan. |
| 2.4 | STA, typical corner | PARTIAL | after CTS: WNS −2.13 ns at 30 ns. Not sign-off: no SPEF from a routed and extracted design. |
| 2.4a | Die area vs the 10–11 mm² target | OPEN | a routable core needs about 40–50 % utilisation, so about 14–16 mm² (ARCH) unless the logic shrinks (area and timing report, section 6) |
| 2.5 | STA, slow corner (1.08 V, 125 °C) | PARTIAL | the slow library exists for the standard cells. The SRAM macro slow libraries are not in the downloaded set. |
| 2.6 | IO ring: IHP `sg13g2_io` pads, ESD, power pads, bond plan | OPEN | the core is placed with pins on the die edge; the pad ring is not built (`VZP1_LINK_PROTOCOL.md` has the electrical plan) |
| 2.7 | DRC (KLayout IHP deck) | BLOCKED | KLayout and the IHP DRC deck are not installed here; OpenROAD routing DRC only |
| 2.8 | LVS (KLayout / Netgen) | BLOCKED | same |
| 2.9 | Antenna, density / fill, seal ring, logo | OPEN | |
| 2.10 | IR drop / EM | OPEN | the OpenROAD `psm` analysis was not run |
| 2.11 | Power estimate | PARTIAL | OpenSTA vectorless (default activity), typical corner |

## 3. Test and bring-up

| # | Item | Status | Evidence |
|---|---|---|---|
| 3.1 | JTAG IDCODE, halt / resume, bus access, resets | DONE | `tb_vzp1_top +JTAG=1` (HDL-SIM) |
| 3.2 | MBIST of every macro, from JTAG or software | DONE | MBIST pass 0x32, fault 0x280036 (HDL-SIM) |
| 3.3 | Scan insertion + ATPG | OPEN | no ATPG tool; the design is scan-friendly (section 3 of the RTL completion report) |
| 3.4 | FPGA prototype of the whole chip plus companion | PARTIAL | `fpga/vzp1_fpga_top.sv` simulated. Not FPGA TESTED (no board). |
| 3.5 | Bring-up guide | DONE | `VZP1_FPGA_VALIDATION_GUIDE.md`; reused for silicon with the same firmware |

## 4. Before any tape-out decision (owner's decisions)

1. Close items 1.4, 1.6, 2.4–2.10 and 3.3.
2. Run the prototype on a real FPGA board. This needs a board purchase, so the owner's approval is needed.
3. Choose a shuttle and its deadline, then confirm the die size against the shuttle's slot.
4. Get a review by someone with IHP tape-out experience.
