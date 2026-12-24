# VOID ZERO PROCESSOR — RTL implementation plan

## 1. Done in this phase (HDL-SIM)
| File | Content | Lines | Tests |
|---|---|---|---|
| `rtl/vz_rv32_core.sv` | control CPU, RV32I + M-mode Zicsr, traps, external interrupt, retirement trace | 293 | `tests/test_hw_core.py` (lock step vs ISS, compiled C, mutations) |
| `rtl/vz_soc_small.sv` | `vz_rst_sync`, `vz_clk_gate`, `vz_irq_ctrl`, `vz_sysctl`, `vz_soc_axil_m` | 189 | through the SoC tests |
| `rtl/vz_soc_top.sv` | SoC top: bus, ROM, ECC SRAM (existing `vz_mem_ecc`), flash port, debug port, existing bridge + existing `vz_multi_engine2` | 269 | `tests/test_hw_soc.py` |
| `rtl/tb/tb_rv32_core.sv`, `rtl/tb/tb_soc.sv` | testbenches (reuse existing `rtl/tb/axi_mem_file.sv`) | — | — |
| `fw/` | crt0, linker script, C firmware (boot, cluster bring-up, job runner, interrupt + fault handling) | 105 lines of C + 40 of assembly | compiled by clang for rv32i in the test |
| `tools/rv32_iss.py`, `tools/rv32_asm.py` | reference ISA model, encoder | — | — |
| `tools/vz_soc_sim.py` | build / run helper | — | — |
| `tools/synth_sky130.sh` | sky130 cell mapping (SYNTH-EST) | — | — |

Directive §7 checklist:
* Top level: done (v0).
* CPU integration: done.
* AI processing units: reused, existing.
* Memory controller interface: AXI masters exposed; DRAM controller is IP.
* Interconnect: reused.
* Control logic: done.
* Clock and reset: done (gate + synchronisers; PLL is IP).
* Interrupt handling: done.
* Power / thermal interfaces: done (digital side).

## 2. Next RTL steps (ordered)
1. **3×3 mesh (8 engines) SoC configuration** in simulation. The parameters exist; the cost is simulation time.
2. **AXI interconnect** so the CPU reaches DRAM, and engines share memory ports with QoS.
3. **Watchdog + reset cause**, and a **timer** (mtime / mtimecmp) for the control CPU.
4. **QSPI flash controller** (replaces the behavioural flash port); **UART**.
5. **Security block**: SHA-256 engine, OTP interface model, signature check in the boot ROM. (Optionally reuse a
   reviewed open-source SHA core — licence review first.)
6. **Hardware task queue** for the Intelligence Controller (`vz_task_pull` exists as a building block).
7. **Application CPU integration** (open-source RV64 core after licence review) + caches + coherent path to DRAM.
8. **SRAM macro wrappers** for a chosen PDK (`vz_sram_wrap` has the port shape) and **DFT**: scan insertion, MBIST
   on every macro (`vz_mbist` exists), JTAG TAP.
9. **Low-power intent (UPF)**: power domains per cluster, isolation, retention; the clock gate becomes the library
   ICG.

## 3. Rules for the RTL work
* Existing `rtl/` files are instantiated, not copied or edited, unless a bug is found. A bug fix goes in its own
  commit with a test.
* Every new block gets a reference model or a self-checking testbench before integration. Formal properties are
  added for control logic (the existing `rtl/formal` style).
* Synthesis with `tools/synth_sky130.sh` on every new block, to keep a SYNTH-EST area record.

## Added by the QMV memory-area study (2026-12-24)
| Item | State |
|---|---|
| QMV tile memories in single-port SRAM macros (`rtl/vz_tile.sv` / `vz_qmv_unit.sv` `MEM = 1`, hybrid `MEM = 2`) | **done**: HDL-SIM cycle-identical, SYNTH-EST −83 % |
| engine2: expose the QMV `LANES` / `BANK_AW` / `MEM` parameters (today engine2 always builds QMV at LANES 16, BANK_AW 12) | needed for the VZP-1 engine; not done |
| engine2 program memory 64 × 128 → 2 × 64x64 macros (single port: host writes while idle, fetch reads while running) | next; estimated −0.55 … −0.98 mm² placed |
| VPU banks (2 read ports) → duplicated single-port macros | next; estimated −0.24 … −0.67 mm² placed |
| QMV `XB` (combinational read) → macro with one extra cycle in the quantiser FSM | optional; changes cycle counts |
| off-chip memory link controller and JTAG TAP for VZP-1 | not designed |
