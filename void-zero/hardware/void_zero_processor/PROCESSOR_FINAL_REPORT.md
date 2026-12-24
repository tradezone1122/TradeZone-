# VOID ZERO PROCESSOR — Phase report (2026-12-24)

Labels: HDL-SIM / FORMAL / SYNTH-EST / ARCH-MODEL / PUB / PROPOSAL (definitions in `00_AUDIT_AND_GAPS.md`).
**PHYSICAL: nothing.** No part of the processor has been manufactured, programmed into an FPGA, or measured on
hardware.

## Update — QMV memory-area study (second pass, same day; details in `QMV_MEMORY_AREA_STUDY.md`)
| Result | Value | Label |
|---|---|---|
| QMV (LANES 2, BANK_AW 8) with flip-flop memories, IHP SG13G2 130 nm | 15.96 mm² of cells; 92 % of it (14.64 mm²) is memory built from flip-flops; the arithmetic is ≈ 0.6 mm² | SYNTH-EST |
| the 189,409 flip-flops | 182,272 tile memory bits + 1,216 read registers + 457 tile control + 2,912 XB / QB / P + 1,562 unit registers + 1,000 lane pipelines (IHP count 189,419) | SYNTH-EST + tool inventory |
| SRAM version (`MEM = 1`, new, single-port IHP macros) | 1.32 mm² of cells + 19 macros 1.39 mm² = **2.71 mm² (−83 %)**; hybrid 3.76 mm²; 64-word bank 2.32 mm² | SYNTH-EST + PUB-LEF |
| equivalence | bit-exact vs model and **identical cycle counts** for MEM 0 / 1 / 2 in 6 scenarios (Q4G64 + MXFP4, 3 sizes); SRAM wrapper formally proven (bounded) | HDL-SIM / FORMAL |
| VZP-1 at 10 mm² | core after the pad ring is 6.77 mm²; the kept blocks need 9.03 mm² placed at 60 % utilisation → **does not fit**. With BANK_AW 6 (done) and two further memory conversions (estimated) 7.37 mm²: fits only at ~70 % utilisation or on a ~10.7–11 mm² die | SYNTH-EST + PUB-LEF + ASSUMPTION |
| removed / deferred for VZP-1 | mesh + bridge removed; attention, MoE, top-k, PLL, temperature sensor, DRAM / PCIe PHYs deferred; CPU RAM 64 → 4 KiB; ROM → firmware size | decision |
| pre-existing test failure found | `tests/test_rtl_a5.py::TestEngine2::test_errors` expects opcode 10 to be illegal; it is TOPKD since commit `035f7e9`. It fails on `81041dc` too; not changed here. | HDL-SIM |

## Done and tested in this phase
| Item | Result | Label |
|---|---|---|
| control CPU `vz_rv32_core` (RV32I + M-mode Zicsr) | lock step with an independent ISA model: 12 random programs, 9,398 records, 498 traps, 149 interrupts, random wait states 0–7; clang-compiled C program (18,618 instructions) correct; 3 / 3 injected bugs caught | HDL-SIM |
| SoC v0 = CPU + ROM + ECC SRAM + IRQ + system / thermal controller + **existing** bridge + **existing** 2×2 mesh with 3 engines | firmware (clang, rv32i) boots, checks the image, powers the cluster, runs the tensor-parallel QMV + gather + SiLU job: **bit-exact** vs the device model; 4 DONE interrupts; 306,058 job cycles | HDL-SIM |
| thermal | throttling at 90 °C: still bit-exact, ×1.056 cycles; trip 2 cycles after 105 °C, cluster stopped | HDL-SIM |
| ECC | 1-bit flip repaired by the scrubber, job bit-exact; 2-bit flip → load access fault caught by firmware, never written back | HDL-SIM |
| boot | corrupted image refused (checksum), cluster never started | HDL-SIM |
| sizes in sky130 cells | control CPU 84,509 µm²; system controller 5,677; IRQ 1,137; AXI master 3,043; existing bridge 382,649; existing router 121,009; existing QMV unit (small test size, buffers as flip-flops) 7,735,340; VPU 665,194 | SYNTH-EST |
| package, board, fabrication, cost, roadmap, verification plan | 13 documents + audit + reuse table; 5 editable SVG drawings | PROPOSAL / PUB |

## Answers to the 11 questions (directive §14)

**1. How will the physical VOID ZERO part look?**
A square compute module, 52.5 × 52.5 mm, with a 40 × 40 mm metal heat spreader on top and a land grid on the
bottom. It sits in an LGA socket under a CPU-style cooler (`diagrams/package_exterior.svg`).

**2. Size and dimensions?**
* Module: 52.5 × 52.5 mm, about 4.2 mm high above the socket.
* IHS: 40 × 40 × 2 mm.
* 1,792 lands at 1.0 mm pitch.
* The die size is not claimed (needs P&R).

**3. What is inside?**
* the SoC die, with:
  * a control CPU and 4 application cores;
  * 8 VOID engines in 2 clusters on a mesh;
  * SRAM with ECC;
  * the memory controller;
  * PCIe;
  * interrupt, power / thermal and security blocks.
* 32 GB of LPDDR5X beside the die.

See `diagrams/processor_block_diagram.svg` and `diagrams/die_floorplan.svg`.

**4. How do they work together?**
1. The CPUs prepare programs and weights.
2. Programs go to the engines as mesh messages through the host bridge.
3. Engines stream weights from DRAM through their own ports and exchange activations over the mesh.
4. Each engine reports DONE by interrupt.
5. The system controller can throttle at any time without changing results.

The firmware path is shown working in HDL-SIM; `PROCESSOR_MASTER_ARCHITECTURE.md` §4 walks through it.

**5. How does it mount on the motherboard?**
Through an LGA compression socket with a load plate, a retention frame and a back plate. The cooler is screwed
through the board.

**6. How does it connect to memory and storage?**
* Memory: inside the module (LPDDR5X, 128-bit, 136.5 GB/s by arithmetic).
* Storage: two M.2 NVMe slots on the board over PCIe Gen4 ×4 each.
* Boot: QSPI flash on the board.

**7. How will it run the VOID ZERO system?**
1. The boot ROM checks the image in flash and powers up the cluster (implemented, HDL-SIM).
2. The application CPUs run Linux and the VOID platform: model import, orchestrator, projects, local cloud.
3. The runtime lowers VOID LANG / VZX to VZX-H programs for the engines. This is the same software contract as
   today. VZP-0 already runs such a job image from firmware.

**8. Which parts already exist in the project?**
* The AI engine with all its units.
* The mesh, the host bridge, the ECC memory, MBIST, and the formal proofs.
* The VOID ISA tool chain.
* The software platform.

The full table is `COMPONENT_REUSE_TABLE.md`.

**9. What still needs development?**
* The application CPU (open-source core after licence review).
* The 3×3 mesh in simulation.
* An AXI interconnect to DRAM; timer, watchdog, UART and QSPI controller; security block; hardware task queue.
* SRAM macros, DFT, UPF.
* Physical design (P&R / STA).
* Licensed LPDDR5X and PCIe IP.
* The package substrate, socket and motherboard.

All of it is listed in `RTL_IMPLEMENTATION_PLAN.md` §2.

**10. What will the first real chip cost?**
* Test chip: about **€62,000–73,000** of fabrication for a 10 mm² IHP 130 nm MPW (PUB), plus packaging (quote)
  and about $5k–25k of boards and lab equipment (estimate). The memory-area study shows that the reduced VZP-1 may
  need ~10.7–11 mm² (about +€5k–8k at the same price), unless place and route reaches ~70 % utilisation.
* FPGA prototype before that: $249–14,995 for the board (PUB).
* Product-class 28 nm samples: about €0.25M–0.6M of MPW fabrication for an assumed 20–40 mm² die, plus IP and EDA
  licences (quote only).
* Production masks: $1M–3M (PUB).

Breakdown: `COST_ESTIMATION.md`.

**11. Steps from here to a real chip?**
1. Extend the SoC RTL.
2. FPGA prototype: the first physical results.
3. Open-PDK physical design to sign-off.
4. MPW test chip and bring-up.
5. Application CPU + security.
6. VZP-2 with licensed IP, substrate, socket and board.
7. 28 nm samples.
8. Production.

Each step needs the owner's approval before any purchase (`DEVELOPMENT_ROADMAP.md`).

## Problems met and how they were handled
* The core lock-step test first differed by one record. The testbench ended before logging the final store, so the
  testbench was fixed; the core was correct.
* The ECC single-bit test first saw no corrected-read interrupt. The patrol scrubber had already repaired the word,
  which is correct behaviour. Repair counters were added so the test can see it.
* The ECC double-bit test first injected before the firmware wrote the word. The injection was moved into the job.
* The sky130 liberty file was not at the first URL tried. It was taken from OpenROAD-flow-scripts (Apache-2.0),
  kept outside the repository, and used only as Yosys input.

## Not claimed
* No clock frequency, power, die area after P&R, or tokens/s for silicon.
* No comparison with NVIDIA or any other processor.
* No 1600 physical cores: 1600 / 10,000 / 100,000 are logical worker counts.
