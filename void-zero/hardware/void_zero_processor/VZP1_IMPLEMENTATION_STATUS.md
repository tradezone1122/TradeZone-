# VZP-1 implementation status

VZP-1 is a demonstrator chip: IHP SG13G2 130 nm with one reduced VOID engine, the existing control CPU, a 4 KiB RAM,
a boot ROM and SRAM macros, plus an external FPGA companion for weights.

**Rules.** No purchase, no fabrication order, no financial commitment. VZP-2 is a separate project.

## Status legend

The status legend is the one the directive asks for. Each word means the evidence exists in this repository.

| Status | Meaning |
|---|---|
| IMPLEMENTED | RTL / firmware / script written, lint clean |
| SIMULATED | passes HDL simulation tests (Verilator / Icarus) |
| FORMALLY PROVEN | Yosys SAT / SMT induction proof passes |
| SYNTHESIZED | maps to IHP standard cells + SRAM macros (Yosys) |
| PLACED AND ROUTED | OpenROAD placement / clock tree / routing on IHP SG13G2 |
| TIMING VERIFIED | OpenSTA meets the constraints (**not reached**: see below) |
| FPGA TESTED | ran on a real FPGA board (**not reached**: no board) |
| PHYSICALLY FABRICATED | silicon (**not reached**: needs the owner's approval and a shuttle) |

## Per block

| Block | Files | Highest status reached |
|---|---|---|
| Engine, VZP-1 configuration (QMV LANES 2, reduced banks, SRAM program memory, divider multicycle) | `rtl/vz_engine2*.sv`, `vz_qmv_unit.sv`, `vz_tile.sv` | SIMULATED + FORMALLY PROVEN (sequencer, 4 build options; QMV unit, DIVW 0 / 4) + SYNTHESIZED + PLACED |
| Control CPU (RV32I + Zicsr, existing) | `rtl/vz_rv32_core.sv` | SIMULATED (riscv-tests earlier; boot + firmware here) + SYNTHESIZED + PLACED |
| Boot ROM + firmware | `fw/vzp1/` (ROM 860 B, app 1,384 B) | IMPLEMENTED + SIMULATED (boot, header checks, error codes) |
| 4 KiB RAM, SECDED ECC + scrub | `rtl/vzp1_ram_ecc.sv` (1 × 1024x64 macro) | SIMULATED (fault injection) + SYNTHESIZED |
| FPGA memory link (chip + FPGA ends) | `rtl/vzp1_link.sv`, `vzp1_link_fpga.sv`, `vzp1_async_fifo.sv` | SIMULATED (6 tests, CRC / timeout / recovery) + FIFO FORMALLY PROVEN + SYNTHESIZED |
| JTAG TAP + debug module | `rtl/vzp1_jtag.sv` | SIMULATED + TAP FORMALLY PROVEN + SYNTHESIZED |
| MBIST (all macros) | `rtl/vzp1_mbist.sv` + `vz_mbist` | SIMULATED (pass + injected faults) + SYNTHESIZED |
| Interrupts, sysctl, UART, timer, watchdog, reset cause | `rtl/vzp1_periph.sv`, `vz_irq_ctrl`, `vz_sysctl` | SIMULATED (timer compare IRQ and UART RX not tested) + SYNTHESIZED |
| Chip top | `rtl/vzp1_top.sv` | SIMULATED E2E (9 tests) + SYNTHESIZED + PLACED + CTS |
| FPGA prototype top | `fpga/vzp1_fpga_top.sv` | SIMULATED; not FPGA TESTED |
| Physical design | `tools/synth_vzp1.sh`, `physical/vzp1_pnr.tcl`, `vzp1_sta.tcl`, `vzp1.sdc` | SYNTHESIZED; placement + CTS + global routing run on a 2.8 mm core: **not routable** in 3 runs (2.8 mm: 153,965 then 109,285; 3.4 mm: 57,108, only inside the macro block); detailed routing not started; next: periphery macro floorplan |

## Headline numbers (labelled)

| Item | Value | Label |
|---|---|---|
| E2E job (boot → engine QMV + VPU + DMA → results → IRQ), bit-exact | 80,397 chip cycles, engine 8,850 (core 10 ns / link 13.7 ns simulation clocks) | HDL-SIM |
| Standard-cell area | 3.19 mm² (229,634 cells, 21,691 flip-flops) | SYNTH-EST |
| SRAM macro area | 1.37 mm² (22 macros) | SYNTH-EST (LEF) |
| Placed design | 5.25 mm², 69 % of a 2.8 × 2.8 mm core; **global routing overflows** | P&R-EST |
| Die with the planned pad ring | ≈ 10.2 mm² for the 2.8 mm core, which does not route. If a lower utilisation is needed (40–50 %), the die is ≈ 14–16 mm² unless the logic shrinks; not known until a periphery floorplan routes. | ARCH (ring not built) |
| Core clock, typical | WNS −2.13 ns at 30 ns after CTS, so about 32–33 ns (≈30 MHz) per this STA, before routing | P&R-EST (no SPEF) |
| Core clock, slow (standard cells only) | WNS −20.65 ns at 30 ns, so about 51 ns | P&R-EST |
| Power, vectorless, typical | 71 mW (SRAM macros not counted) | P&R-EST |

## Not reached, with the exact reason

- **TIMING VERIFIED.**
  - Typical WNS is −2.13 ns at 30 ns after CTS: the quantiser multiply → `isum`, and the fp32 epilogue into `t_r`
    and the result SRAM.
  - There is no post-route extracted STA.
  - The fix is the pipelined epilogue (`vz_tile` EPI = 2 exists, but not yet together with the SRAM memories: open RTL work), then another physical run.
- **PLACED AND ROUTED.**
  - Global routing overflows on the 2.8 mm core: 153,965 with the first floorplan, 109,285 with the second.
  - Detailed routing was therefore not started.
  - A 3.4 mm core run still overflows (57,108), but only inside the macro block. The macro arrangement is the
    blocker; the next floorplan places the macros on the periphery (`results/vzp1_pnr/summary.json`).
  - Sign-off DRC / LVS tools (KLayout + IHP decks) are not installed.
- **FPGA TESTED.** No FPGA board. A purchase needs the owner's approval.
- **PHYSICALLY FABRICATED.** Not requested. It needs the owner's approval and an IHP shuttle slot.

## Read next

- `VZP1_RTL_COMPLETION_REPORT.md`
- `VZP1_VERIFICATION_REPORT.md`
- `VZP1_AREA_AND_TIMING_REPORT.md`
- `VZP1_SILICON_READINESS_CHECKLIST.md`
- `VZP1_FPGA_VALIDATION_GUIDE.md`
- `VZP1_LINK_PROTOCOL.md`
