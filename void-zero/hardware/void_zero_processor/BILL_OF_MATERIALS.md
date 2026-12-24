# VOID ZERO PROCESSOR — Bill of materials (PROPOSAL, unpriced unless stated)

Part classes, not orders. Specific manufacturer part numbers are chosen during board design. No purchase without the
owner's approval.

## A. VZP-2 compute module
| # | Item | Qty | Spec | Source |
|---|---|---|---|---|
| A1 | VZP-2 die | 1 | VOID ZERO SoC, 28 nm-class | own design (fabricated by foundry) |
| A2 | LPDDR5X DRAM package | 2 (2 × 64-bit) or 4 (4 × 32-bit) | 32 GB total, 8533 MT/s | DRAM vendors |
| A3 | flip-chip organic substrate | 1 | 52.5 × 52.5 mm, 8–10 layers, 1,792 LGA lands | substrate vendor (NRE + unit) |
| A4 | integrated heat spreader | 1 | 40 × 40 × 2 mm Ni-plated Cu | — |
| A5 | TIM1 | — | between die / DRAM and IHS | — |
| A6 | decoupling capacitors (land-side / die-side) | many | per PDN analysis | — |

## B. Motherboard (mini-ITX)
| # | Item | Qty | Spec |
|---|---|---|---|
| B1 | PCB | 1 | 170 × 170 mm, 10–12 layers |
| B2 | LGA compression socket + load plate + retention frame + back plate | 1 | 1,792 contacts, 1.0 mm pitch (custom contact map) |
| B3 | VCORE multiphase controller + power stages + inductors + output capacitors | 1 + 4–6 phases | about 10–15 A per phase |
| B4 | single-phase regulators (VDDQ / VDD2 / VDDIO / PHY analog / 3.3 V / 1.8 V) | 6–8 | — |
| B5 | board power controller MCU | 1 | sequencing, fan PWM, trip input |
| B6 | QSPI NOR flash | 1 | 64 MiB |
| B7 | 25 MHz crystal + 100 MHz PCIe clock buffer | 1 + 1 | — |
| B8 | M.2 2280 connectors (M key) | 2 | PCIe Gen4 ×4 |
| B9 | PCIe ×8 connector | 1 | host / second board |
| B10 | 2.5 GbE PHY + magnetics + RJ45 | 1 | SGMII / 2500BASE-X interface |
| B11 | USB-C + USB-UART/JTAG bridge chip | 1 | debug |
| B12 | ATX 24-pin + EPS 8-pin connectors | 1 + 1 | power input |
| B13 | fan headers, LEDs, reset / power buttons, straps | — | — |
| B14 | cooler (tower or 92 mm) | 1 | rated ≥ 65 W, mounting to the module socket pattern |
| B15 | NVMe SSDs | 2 | 2 TB + 4 TB class (user's 5 TB target) |

## C. Phase 1 / 2 prototypes (existing products, prices PUB in `COST_ESTIMATION.md`)
| # | Item | Use |
|---|---|---|
| C1 | AMD Kria KV260 (or VCU118) | FPGA prototype of VZP-0 |
| C2 | MPW test-chip packages + test board + FPGA companion | VZP-1 bring-up |
