# VOID ZERO PROCESSOR — CPU architecture

## 1. Two CPU roles
| Role | Needs | VZP-0 | VZP-2 |
|---|---|---|---|
| **Control CPU** | deterministic, small, always on; boot, power / thermal policy, cluster driver, interrupts | `vz_rv32_core` (built) | same core (one or two) |
| **Application CPU** | Linux, Python, the VOID platform (orchestrator, projects, local cloud), compilers | — (testbench / host PC) | 4× RV64GC + MMU, caches (open-source core, licence review first) |

## 2. Control CPU `vz_rv32_core` (built, HDL-SIM)
* ISA: RV32I base. Machine-mode CSRs: `mstatus` (MIE / MPIE), `mie` (MEIE), `mip`, `mtvec` (direct), `mepc`,
  `mcause`, `mtval`, `mscratch`, `mcycle[h]`, `minstret[h]`, `misa`, `mhartid`. `MRET`. Traps for misaligned, illegal,
  ECALL / EBREAK, access fault. Machine external interrupt.
* Micro-architecture: multi-cycle FETCH → EXEC → (MEM), one outstanding bus request, any number of wait states.
  Taken interrupts are checked between instructions, and a fetch is never issued in the same cycle as an interrupt.
* Not implemented: M / A / C extensions, user mode, PMP, timer interrupt. The firmware needs none of them: rv32i code
  is compiled without multiply / divide (checked: no `mul` / `div` in the firmware binary).
* Verification (`tests/test_hw_core.py`, results `results/core_lockstep.json`):
  * Lock step against an independent Python ISA model (`tools/rv32_iss.py`): 12 random programs, 9,398
    retired instructions and traps, 498 traps, 149 interrupts. Wait states were randomized from 0 to 7 cycles.
  * A clang-compiled C program (insertion sort + CRC-32 over 64 words, 18,618 instructions) matches the model and
    Python's `zlib.crc32`.
  * Mutation check: three deliberately injected bugs (signed compare made unsigned, MIE not cleared on trap, `lbu`
    sign-extending) each made the test fail.
* Size (SYNTH-EST, SkyWater sky130_fd_sc_hd, Yosys + ABC, `tools/synth_sky130.sh`):
  * **84,509 µm² cell area**, 9,279 cells, 1,499 flip-flops.
  * About 1,000 of those flip-flops are the 31 × 32-bit register file, which would become a latch array or small
    SRAM after P&R.
  * No timing sign-off.
* Performance (HDL-SIM): about 6.7 cycles per instruction with a 1-cycle ROM (18,618 instructions in 124,473
  cycles in the core testbench, at 2 wait states). That is enough for control. Throughput work is on the engines.

## 3. Application CPU — selection rules (nothing integrated yet)
The project rule is "review the licence first; copy nothing into the project". So the application core is
**not** in the repository. Candidates to review when that step starts:

| Candidate (open-source RISC-V, Linux-capable) | Licence family (to verify from its repository) | Notes |
|---|---|---|
| CVA6 (OpenHW Group) | Solderpad (Apache-style) | 64-bit, MMU, used in several tape-outs |
| Rocket (Chips Alliance) | Apache-2.0 / BSD | Chisel generator; needs the Scala tool chain |
| other OpenHW / lowRISC cores | Solderpad / Apache | evaluate area, Linux support, verification maturity |

Acceptance for the integration step: the licence file is read and recorded; the core is kept as a git submodule or
a vendor drop in its own directory with its licence; Linux boots in simulation or on an FPGA. Until then the VOID
platform runs on a host PC, and the control CPU drives the engines.

## 4. Interfaces between CPU and the rest
* Control CPU ↔ everything: single-master bus (v0). VZP-2 adds an AXI interconnect, so that both CPU types and the
  DMA can reach DRAM and the bridge.
* Interrupts: `vz_irq_ctrl`. Bridge (level), system controller events (level), ECC corrected / uncorrectable (edge),
  board pin (level).
* The cluster-clock gate is respected by `vz_soc_axil_m`: handshakes complete only on enabled edges, so throttling
  never breaks the bridge protocol. This was tested under throttling with bit-exact results.
