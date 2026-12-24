# VOID ZERO PROCESSOR — Motherboard architecture (PROPOSAL)

Drawing: `diagrams/motherboard_block_diagram.svg`.

## 1. Board summary
| Item | Proposal | Note |
|---|---|---|
| form factor | mini-ITX, 170 × 170 mm | fits standard small cases and PSUs |
| layers | 10–12 (estimate) | PCIe Gen4 routing + power planes; to be confirmed by the PCB designer's stack-up |
| processor | VZP-2 module in an LGA compression socket, centre of the board | §2 of `PHYSICAL_PACKAGE_DESIGN.md` |
| memory | **on the module** (32 GB LPDDR5X); no DIMM slots | the memory bus never crosses the board |
| storage | 2 × M.2 2280, PCIe Gen4 ×4 each | weights and project storage (target 5 TB+) |
| host / expansion | 1 × PCIe ×8 connector | link to a host PC, or a second VOID board (mesh bridge over PCIe — software and RTL not built) |
| network | 2.5 GbE PHY + RJ45 | LAN only; the platform keeps its offline / loopback policy |
| debug | USB-C → UART + JTAG bridge chip | firmware console = the SoC debug port in silicon |
| boot | 64 MiB QSPI NOR | job / firmware images (`fw/` image format: magic, version, checksum) |
| clocks | 25 MHz crystal (SoC PLL reference), 100 MHz PCIe reference clock buffer | |
| power input | ATX 24-pin + EPS 8-pin, or 19 V DC | |
| VRM | multi-phase buck for VCORE; single-phase rails for VDDQ / VDD2 / VDDIO / PHY analog | phase count follows from `POWER_AND_THERMAL_DESIGN.md` |
| board power controller | small MCU: power sequencing, power-good, fan PWM, reads `therm_trip` | standard part |

## 2. Inside the processor vs on the board

| Inside the VZP-2 module | On the motherboard |
|---|---|
| die: CPUs, engines, mesh, SRAM, ROM, memory controller + PHY, PCIe controllers + PHY, thermal sensor, PLLs | VRM and power input |
| 32 GB LPDDR5X | NVMe SSDs |
| decoupling capacitors | boot flash, clocks |
| IHS | Ethernet PHY, USB debug bridge, connectors |
| | board power controller, fans, cooler mount |

## 3. Data paths
1. Weights: NVMe → PCIe ×4 → die → LPDDR5X (module), or streamed directly to engines for experts that do not fit.
2. Per-token compute: LPDDR5X → engine AXI ports → engines; mesh for activations.
3. Results / control: engines → mesh → host bridge → CPU → PCIe ×8 (host) or Ethernet (LAN).
4. Power: PSU → VRM → socket core lands → die; the regulator voltage is set by VID from `vz_sysctl` (implemented
   register: `VID`).
5. Safety: the on-die sensor → `vz_sysctl` → throttle (on-die), and above T_CRIT the `therm_trip` pin → board power
   controller → VCORE off (the on-die part is implemented and tested; the board part is a proposal).

## 4. Prototype path for the board
* VZP-0 / VZP-1 do not need this board. FPGA prototyping uses a commercial FPGA board, and the test chip uses an MPW
  test board.
* The VZP-2 board design starts once the module pinout is frozen. This needs the PCIe / LPDDR IP vendors' package
  guidelines.
