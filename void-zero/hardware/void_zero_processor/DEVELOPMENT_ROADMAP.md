# VOID ZERO PROCESSOR — Development roadmap

Each step ends with a gate. No step is "done" without its evidence; purchases and fabrication need the owner's
approval.

| Step | Content | Gate (evidence) | State |
|---|---|---|---|
| **0. Design + SoC v0 in simulation** | audit, architecture, package / board design, control CPU, SoC around the existing engines, firmware | `tests/test_hw_core.py`, `tests/test_hw_soc.py` pass; SYNTH-EST areas recorded | **done (this phase)** |
| 1. SoC v0 extended | 3×3 mesh (8 engines) in sim; timer, watchdog, UART, QSPI controller; formal properties on `vz_irq_ctrl` / `vz_sysctl` / bus | tests + proofs | next |
| 2. FPGA prototype | port VZP-0 to an FPGA board; real DRAM through the vendor memory controller; firmware on the board; the VOID platform on a host PC drives it over PCIe or UART | first PHYSICAL results: a model layer bit-exact on hardware; measured clock and cycles | needs a board (approval) |
| 3. Open-flow physical design | Yosys + OpenROAD on an open PDK (sky130 / IHP SG13G2): P&R, STA, DRC / LVS of VZP-1 | clean sign-off reports; timing at the chosen clock | after 1 |
| 4. VZP-1 test chip | MPW shuttle (IHP 130 nm), packaging, test board | silicon boots firmware; engine computes bit-exact; MBIST / scan pass | needs approval + € |
| 5. Application CPU + security | open-source RV64 core integrated (licence reviewed); secure boot; Linux on FPGA | Linux boots; VOID platform runs on it | in parallel with 3–4 |
| 6. VZP-2 design | 8 engines, LPDDR5X + PCIe IP (licensed), module substrate, socket, motherboard | IP contracts; full verification plan closed | needs funding |
| 7. VZP-2 samples | 28 nm-class MPW → modules → boards | runs models from NVMe locally; measured power and thermals | needs funding |
| 8. Production | full mask, volume packaging, test program | yield / reliability data | needs funding |

## Steps from the current design to a real chip (directive question 11)
1. Finish the SoC RTL items in `RTL_IMPLEMENTATION_PLAN.md` §2 (items 1–4 and 8 minimum for a test chip).
2. Prove it on an FPGA. This is the first PHYSICAL result, and it catches timing, clock-domain and DRAM issues
   that simulation cannot.
3. Choose the test-chip node and PDK (recommendation: IHP SG13G2 via MPW, open PDK), size the chip to the minimum
   area, and replace behavioural memories with the PDK's SRAM macros.
4. Run the open physical-design flow to sign-off: P&R, STA, DRC, LVS, antenna, IR drop. Add DFT (scan, MBIST, JTAG).
5. Submit to the shuttle (owner approval and payment). Meanwhile, build the test board and the bring-up software.
6. Bring up the silicon: power, clocks, JTAG, boot ROM, SRAM BIST, engine test vectors from the existing HDL tests.
7. Feed the measurements (clock, power, bugs) into VZP-2: engine count, LPDDR5X / PCIe IP choice, package and board.
