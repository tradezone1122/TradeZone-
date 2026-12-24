# VOID ZERO PROCESSOR — QMV memory-area study and VZP-1 area budget (2026-12-24)

Starting point: commit `81041dc`. The sky130 synthesis there gave the QMV unit (LANES 2, BANK_AW 8) 7.74 mm² of cells
with 189,409 flip-flops. This study finds out why, builds an SRAM version that keeps the behaviour, and redoes the
VZP-1 test-chip budget. **No engine was added. No physical area, timing, power or silicon result is claimed.**

## Labels used in this document
| Label | Meaning |
|---|---|
| **SYNTH-EST** | Measured by our synthesis: Yosys 0.33 + ABC mapped to **IHP SG13G2 130 nm** standard cells (`sg13g2_stdcell_typ_1p20V_25C.lib`). Cell area only: no placement, no wiring, no utilisation, no timing. Script: `tools/synth_ihp.sh`; raw reports: `results/ihp_synth/*.stat`. |
| **PUB-LEF** | Macro or pad outline (`SIZE w BY h`) from the published IHP-Open-PDK LEF files, as shipped in OpenROAD-flow-scripts `flow/platforms/ihp-sg13g2` (Apache-2.0). Not measured by us. |
| **PUB-LIB / PUB-CFG** | A value from the same published liberty files, or from that platform's `config.mk`. |
| **HDL-SIM / FORMAL** | Icarus simulation result / Yosys SAT proof. |
| **ESTIMATE / ASSUMPTION** | Arithmetic on the above with a stated assumption. **Not a measurement.** |

The library files are inputs only. They are kept outside the repository and none of their contents are copied into it.

## 1. QMV area split (task 1) — flip-flop version, SYNTH-EST, IHP SG13G2
The total is **15.96 mm²** (IHP cells are larger than sky130 cells: `sg13g2_dfrbpq_1` is 48.99 µm²). The rows below
add up to that total exactly (15.9625 vs 15.9624 mm²).

| Group | What | mm² | Flip-flops | Source |
|---|---|---|---|---|
| **flip-flop buffers / memories** | 8 tile memory arrays, their write decode and their read multiplexers (tile MEM=0 minus tile MEM=1) | **14.641** | 183,488 | SYNTH-EST, difference of two runs |
| flip-flop buffers | QMV-unit buffers XB 64×32, QB 64×8, P 11×32 (flip-flop cells only) | 0.143 | 2,912 | flip-flop count × PUB-LIB cell area |
| **pure compute** | 2 × `vz_qmv_lane` combinational (int4 × int8 dot products) | 0.337 | — | SYNTH-EST |
| pure compute | 2 × `vz_epi_lane` combinational (fp32 epilogue multiply / add) | 0.277 | — | SYNTH-EST |
| **control and address** | tile command decode, issue FSM, address generation, error checks, completion tracking | 0.021 | — | SYNTH-EST |
| **other sequential** | lane + epilogue pipeline registers | 0.049 | 1,000 | SYNTH-EST |
| other sequential | tile control registers | 0.022 | 457 | SYNTH-EST |
| other sequential | QMV-unit registers other than XB / QB / P (descriptor state, AXI burst queue, tile-write staging, quantiser state) | 0.077 | 1,562 | SYNTH-EST |
| mixed compute + control | QMV-unit combinational logic: activation quantiser (fp32 max / divide / round), AXI fetcher, descriptor checks, XB / QB multiplexers. It is all one module, so it cannot be split further without restructuring the RTL. | 0.397 | — | SYNTH-EST |

**Result: 92 % of the QMV area is memory built from flip-flops. The arithmetic itself is about 0.6 mm².**

## 2. Where the 189,409 flip-flops are (task 2)
The sky130 run counted 189,409 flip-flops. The IHP run counts 189,419, with the same RTL and a different cell mapping.
The IHP count splits exactly as follows:

| Group | Flip-flops | Evidence |
|---|---|---|
| tile memory arrays (8 arrays, inventory below) | **182,272** | Yosys `memory -nomap` inventory (`results/memory_inventory.txt`), equal to the RTL declarations |
| registered read outputs of those arrays (codes 2×256, activations 512, activation meta 64, weight meta 2×32, results 2×32) | 1,216 | sync-read registers created by `memory_map` |
| tile control / pipeline registers | 457 | flip-flops left in the tile once the arrays are SRAM (MEM=1 run) |
| QMV unit: XB 2,048 + QB 512 + P 352 | 2,912 | RTL declarations |
| QMV unit: other registers | 1,562 | 4,474 in the unit module − 2,912 |
| 2 × QMV lane pipeline | 744 | SYNTH-EST, 372 each |
| 2 × epilogue lane pipeline | 256 | SYNTH-EST, 128 each |
| **total** | **189,419** | = 183,945 (tile) + 4,474 (unit) + 744 + 256 |

## 3. Memory inventory (task 3) — QMV LANES 2, BANK_AW 8, ACT_AW 5, OUT_AW 8, EPI 1, MW 1, WDW 256
All tile memories have one write port and one read port in the RTL. Read latency is 1 cycle (synchronous). Writes and
the reads that matter never happen in the same cycle (the reason is in the "Writes / reads" column). That is what
allows **single-port** macros.

| Memory | Depth × width | Copies | Bits | Writes / reads | Latency needed | SRAM macro? |
|---|---|---|---|---|---|---|
| weight codes `bank` | 256 × 256 | 2 (one per lane) | 131,072 | written by the unit's weight fetcher **only while the tile is idle**; read at `iaddr` every issue cycle **only while busy** | 1 cycle, sync | **yes**: 4 × 256x64 per lane |
| weight meta `wmeta` | 256 × 32 | 2 | 16,384 | as codes; every lane reads the **same** address | 1 cycle | **yes**: both lanes in 1 × 256x64 (bit mask) |
| activations `actbuf` | 32 × 512 | 1 | 16,384 | written by the quantiser while idle; read at group `g` while busy | 1 cycle | **yes**: 8 × 64x64 (half depth used) |
| activation meta `ameta` | 32 × 64 | 1 | 2,048 | as activations | 1 cycle | **yes**: 1 × 64x64 |
| results `mem` | 256 × 32 | 2 | 16,384 | written by the epilogue while busy; read by the unit's result copy (state S_RES) after `done` | 1 cycle | **yes**: both lanes in 1 × 256x64 (bit mask) |
| `XB` (unit) | 64 × 32 | 1 | 2,048 | written one word per cycle; read **combinationally** at `ak` | 0 cycles | not without an FSM change (one more cycle); kept in flip-flops |
| `QB` (unit) | 64 × 8 | 1 | 512 | one byte per cycle in; **all 64 read in one cycle** (512-bit tile write) | — | no (64 read ports: an assembly register) |
| `P` (unit) | 11 × 32 | 1 | 352 | descriptor; all words read in parallel by the checks | — | no (registers) |
| `fq` (unit) | 4 × 9 | 1 | 36 | AXI burst queue | — | no (registers) |

Published macro data used (PUB-LEF). The IHP set used here offers only single-port 64-bit-wide macros, plus 1024×8
and 1024×16:

| Macro | Size (µm) | mm² | µm² per bit |
|---|---|---|---|
| RM_IHPSG13_1P_64x64_c2_bm_bist | 784.48 × 64.36 | 0.0505 | 12.33 |
| RM_IHPSG13_1P_256x64_c2_bm_bist | 784.48 × 118.78 | 0.0932 | 5.69 |
| RM_IHPSG13_1P_512x64_c2_bm_bist | 784.48 × 191.34 | 0.1501 | 4.58 |
| RM_IHPSG13_1P_1024x64_c2_bm_bist | 784.48 × 336.46 | 0.2639 | 4.03 |
| RM_IHPSG13_1P_2048x64_c2_bm_bist | 784.48 × 626.70 | 0.4916 | 3.75 |
| flip-flop memory in the QMV tile (cell + decode + multiplexer) | — | — | **80.3** (SYNTH-EST: 14.641 mm² / 182,272 bits) |

Published access time (PUB-LIB, typical corner 1.2 V / 25 °C, 256x64): clock to `A_DOUT` is 3.07–3.27 ns over the
load / slew table. That time is used up in the cycle that feeds the lanes. Whether it closes at a given clock has
**not** been checked (no STA).

## 4. The SRAM-based QMV (task 4)
* `rtl/vz_tile.sv` gains a parameter `MEM`:
  * `0` = the original flip-flop arrays. This is the default; that code path is unchanged.
  * `1` = every tile memory in SRAM macros.
  * `2` = hybrid: codes, weight meta and results in SRAM; activations and activation meta in flip-flops.
* `rtl/vz_qmv_unit.sv` passes `MEM` through.
* `MEM != 0` needs `EPI = 1, CW = 1, MW = 1` (the configuration used in the engine today). Any other combination
  stops elaboration with an error. The MW = 8 / CW = 2 variants write several words per cycle and would need more
  ports; they stay in flip-flops.
* New files:
  * `hardware/void_zero_processor/rtl/sram/vz_sram_1p.sv`: one logical memory tiled onto 64-bit IHP macros in width
    and stacked in depth, with a bit mask.
  * `rtl/sram/ihp_sram_models.sv`: behavioural models written for this project from the published pin list.
    **They are not the vendor models.** They return **junk on every cycle without a read**, so a design that relied on
    output hold or on read-during-write would fail its tests.
  * `rtl/sram/ihp_sram_blackbox.v`: pin lists for synthesis.
* Port rule used: a write (only while idle) takes the port; in every other cycle the memory reads the current issue
  address. That address is stable while the tile is stalled, so no output hold is needed.
* Supported data formats are unchanged: Q4G64 (scale / min) and MXFP4 (E2M1 + E8M0, `MXF = 1`). Both are tested.

## 5. Implementations compared (tasks 5 and 6), QMV LANES 2 BANK_AW 8, IHP SG13G2
| Implementation | Standard cells (SYNTH-EST) | Flip-flops | Macros (PUB-LEF) | Total cell + macro | vs flip-flops |
|---|---|---|---|---|---|
| flip-flop arrays (MEM=0, original) | 15.962 mm² | 189,419 | — | **15.96 mm²** | — |
| **SRAM macros (MEM=1)** | 1.321 mm² | 5,931 | 10 × 256x64 + 9 × 64x64 = 1.386 mm² | **2.71 mm²** | −83 % |
| hybrid (MEM=2) | 2.826 mm² | 24,939 | 10 × 256x64 = 0.932 mm² | **3.76 mm²** | −76 % |
| SRAM, bank 64 words per lane (MEM=1, BANK_AW 6) | 1.322 mm² | — | 1 × 256x64 + 18 × 64x64 = 1.002 mm² | **2.32 mm²** | −85 % |

* **Synthesis confirms the conversion.** The MEM=1 netlist contains no memory flip-flops: 19 macro instances, and
  5,931 flip-flops left for control and pipelines.
* The hybrid loses at this size. Even a half-used 64x64 macro (12.3 µm² per bit) is far smaller than a flip-flop bit
  (80.3 µm²). Flip-flops are only right for the small or many-port buffers (XB, QB, P, fq), which every variant keeps.
* These totals are cell and macro areas. The placed area (utilisation, halos) is in §7.

## 6. Verification (task 7)
| Check | Result | Label |
|---|---|---|
| `tests/test_hw_qmv_sram.py`: 6 scenarios × MEM 0 / 1 / 2. Q4G64 with 3 row passes, an expert index, activation reuse and AXI gaps (0 % / 35 %); a K 2048 long stream; error descriptors; MXFP4 with E8M0 edge scales. Sizes: LANES 16 BANK_AW 12 (default), LANES 2 BANK_AW 8, LANES 2 BANK_AW 6. | **all pass**: memory after each run = device model, bit for bit; error codes equal; **cycle count, AXI beat count and tile cycles identical across MEM 0 / 1 / 2** | HDL-SIM |
| `formal/fv_sram_1p.sh`: the SRAM wrapper against a plain array, any sequence of reads / masked writes / idle cycles, junk output on non-read cycles | 32×40 (one macro, zero-extended address) and 2×576 (9 macros side by side): **PROVEN, bounded, 6 cycles from equal (zero) contents**. 128×72 (depth stacking): **still running at commit time** (`results/formal_sram_1p.txt`). The first 256×72 attempt was **killed for lack of memory** (no counterexample); it was rerun at 128×72. | FORMAL (bounded) |
| existing QMV-unit formal proof (`rtl/formal/fv_qmv.ys`, OUTS 4 MW 1 WDW 256) on the modified RTL | **PROVEN** (31 s) | FORMAL |
| existing QMV / engine suites `tests/test_rtl_a5.py`, `test_rtl_qmv_mx.py`, `test_rtl_qmv_bf16.py` | 15 pass, **1 fails: `TestEngine2::test_errors` ("illegal op 10")**. It also fails on the unmodified commit `81041dc`: since commit `035f7e9` opcode 10 is TOPKD, so the test's expectation is out of date. **Pre-existing; not caused by this study and not changed here.** | HDL-SIM |
| `tests/test_hw_soc.py`, `tests/test_hw_core.py` (SoC v0 with the default MEM = 0) | **6 / 6 pass** | HDL-SIM |

Not proven formally: equivalence of the whole tile at MEM=0 against MEM=1. The fp32 epilogue makes a SAT miter
expensive. The evidence for the tile is the cycle-identical simulations above, together with the wrapper proof.

## 7. VZP-1 area budget, 10 mm² (task 8)
### Floor (IHP SG13G2)
| Item | Value | Label |
|---|---|---|
| die | 10.0 mm², square, 3,162 µm side | MPW minimum billed area (PUB, `COST_ESTIMATION.md`) |
| seal-ring offset | 70 µm | PUB-CFG |
| pad / corner cell | 80 × 180 µm / 180 × 180 µm | PUB-LEF `sg13g2_io` |
| core power ring + spacing | 30 µm per side | ASSUMPTION |
| **core left for logic and macros** | **2,602 µm side = 6.77 mm²** (the ring takes 32 % of the die) | arithmetic |
| pad sites | 132; needed ≈ 69 (45 signals incl. an assumed 22-pin off-chip link + 12 power pairs) | arithmetic / ASSUMPTION |
| standard-cell utilisation | 0.60 (sensitivity 0.5 / 0.7 below) | ASSUMPTION |
| macro halo / channels | macro area × 1.15 | ASSUMPTION |

### Blocks (placed = cells / 0.6 + macros × 1.15)
| Block | Cells mm² | Macros mm² | Placed mm² | Source | Decision |
|---|---|---|---|---|---|
| QMV unit, SRAM version, LANES 2 BANK_AW 8 | 1.321 | 1.386 | 3.795 | SYNTH-EST + PUB-LEF | keep (reduced) |
| VPU, L 2 AW 8 DMAX 16 (banks 2 × 128×32 with 2 read ports, in flip-flops) | 1.292 | 0 | 2.153 | SYNTH-EST | keep (reduced) |
| engine2 sequencer + 64×128 program memory (flip-flops) | 0.752 | 0 | 1.253 | SYNTH-EST | keep |
| general DMA (`vz_dma_w`, 256-bit) | 0.071 | 0 | 0.118 | SYNTH-EST | keep |
| AXI4-Lite host wrapper (`vz_engine2_axi`) | 0.055 | 0 | 0.092 | SYNTH-EST | keep: the CPU drives it directly |
| control CPU `vz_rv32_core` | 0.165 | 0 | 0.275 | SYNTH-EST | keep |
| system / power / thermal controller | 0.011 | 0 | 0.018 | SYNTH-EST | keep |
| interrupt controller + CPU AXI4-Lite master | 0.008 | 0 | 0.013 | SYNTH-EST | keep |
| CPU data RAM 4 KiB + ECC (1024×39 in one 1024x64 macro) | 0.005 | 0.264 | 0.312 | PUB-LEF + SYNTH-EST | **reduce** from 64 KiB (that would be 4 × 2048x64 = 1.97 mm²) |
| boot ROM: the current 6.7 KB firmware as a standard-cell ROM | 0.041 | 0 | 0.069 | SYNTH-EST | **reduce** from 64 KiB address space |
| MBIST controller (`vz_mbist`; the macros have BIST ports) | 0.007 | 0 | 0.011 | SYNTH-EST | keep |
| off-chip memory link to an FPGA companion (replaces the DRAM controller) | 0.05 | 0.101 | 0.200 | ASSUMPTION (no RTL) + PUB-LEF FIFOs | **new, not designed** |
| clock / reset (external clock, reset synchroniser, clock gate) | 0.005 | 0 | 0.008 | ASSUMPTION | **PLL deferred** |
| JTAG TAP + debug | 0.02 | 0 | 0.033 | ASSUMPTION (no RTL) | **new, not designed** |
| scan DFT: 28,197 flip-flops → scan flip-flops (+14.5 µm² each) | 0.409 | 0 | 0.682 | PUB-LIB × SYNTH-EST count | keep |
| attention, attention v2, MoE router, top-k | 0.363 | 0 | 0.605 | SYNTH-EST | **defer** to VZP-2 |
| mesh host bridge (`vz_mesh_host_axil`, queues in flip-flops) | 0.791 | 0 | 1.319 | SYNTH-EST | **remove** (one engine, no mesh) |

### Does it fit?
| Step | Placed mm² at util 0.5 / **0.6** / 0.7 | Square die needed at 0.6 | Label |
|---|---|---|---|
| S0: the kept blocks above, QMV SRAM BANK_AW 8 | 10.43 / **9.03** / 8.03 | 12.7 mm² | SYNTH-EST + PUB-LEF + ASSUMPTION |
| S1: + QMV bank 64 words per lane (BANK_AW 6; per pass (rows / 2) × groups ≤ 64) | 10.00 / **8.59** / 7.59 | 12.2 mm² | SYNTH-EST + PUB-LEF, **tested bit-exact** |
| S2: + engine2 program memory into 2 × 64x64 macros — **RTL change not made** | 9.05 / **7.82** / 6.95 | 11.3 mm² | ESTIMATE (saving 0.55–0.98 mm²) |
| S3: + VPU banks into duplicated macros 4 × 256x64 — **RTL change not made** | 8.42 / **7.37** / 6.62 | 10.7 mm² | ESTIMATE (saving 0.24–0.67 mm²) |
| core available in a 10 mm² die | **6.77** | — | arithmetic |

**Result:** with the logic kept above, VZP-1 does **not** fit a 10 mm² die at 60 % utilisation. Even after all
four steps it needs 7.37 mm² against 6.77 mm² of core. It fits only at about 70 % utilisation, or with a die of about
10.7–11 mm². At the published IHP price that is about (die − 10 mm²) × €7,300 more: roughly +€5k–8k. Which of the two
holds is decided by place and route, not by this estimate.

## 8. Remove / reduce / defer for the first test chip (task 9)
| Action | Item | Reason | State |
|---|---|---|---|
| **remove** | VC mesh routers + host bridge | one engine: the CPU writes the engine wrapper's AXI4-Lite registers | decided |
| **defer to VZP-2** | attention, attention v2, MoE router, top-k units | not needed to prove the QMV + VPU silicon; 0.6 mm² placed | decided |
| **defer** | PLL, on-die temperature sensor, DRAM PHY / controller, PCIe | no open macro used here / licensed IP; the board supplies the clock; temperature register written by the board | decided |
| **reduce** | QMV to LANES 2; weight bank to 64 words per lane (BANK_AW 6) | measured: −0.44 mm² placed; tested bit-exact | done (option `BANK_AW` exists) |
| **reduce** | CPU data RAM 64 KiB → 4 KiB; boot ROM → firmware size | 1.97 mm² of macros would not fit | budgeted |
| **convert** | QMV tile memories to SRAM macros | −83 % QMV area; synthesised, tested | **done** (`MEM = 1`) |
| **convert (next)** | engine2 program memory and VPU banks to macros | estimated −0.8 to −1.6 mm² placed | RTL change needed |
| **add** | off-chip link controller, JTAG TAP | required for a working test chip | not designed |

## 9. VZP-1 and VZP-2 kept apart (task 10)
* **VZP-1** (first experimental chip, IHP 130 nm, ~10–11 mm²):
  * one reduced engine (QMV LANES 2, VPU L 2), the control CPU, 4 KiB of RAM, the firmware ROM;
  * an off-chip link to an FPGA that holds the weights.
  * Its purpose is to prove that the RTL works in silicon. It is not meant to be fast, and no throughput is claimed for
    it.
* **VZP-2** (product processor, 28 nm-class, 8 engines; `PROCESSOR_MASTER_ARCHITECTURE.md`):
  * The default QMV size (LANES 16, BANK_AW 12) holds **19.0 Mbit of tile memory per engine**:
    * codes 16 × 4096 × 256;
    * weight meta 4096 × 512;
    * results 256 × 512;
    * activations and meta 32 × 576.
  * Even at the best IHP density (2048x64, 3.75 µm² per bit) that is ≥ 71 mm² per engine in 130 nm. VZP-2 is
    therefore not a 130 nm chip.
  * Its memory area must come from the target node's SRAM compiler data, which this study does not have. **No VZP-2
    area is estimated here.**

## 10. Reproduce
```
python3 -m pytest -q tests/test_hw_qmv_sram.py                                     # HDL-SIM equivalence
hardware/void_zero_processor/formal/fv_sram_1p.sh                                  # FORMAL (bounded)
hardware/void_zero_processor/tools/synth_ihp.sh <sg13g2 typ lib> <out> inv qmv0 qmv1 qmv1b6 qmv2 cpu eng engaxi bridge ecc mbist
ROMV=<out>/vz_boot_rom.v ... synth_ihp.sh <lib> <out> rom   # after: python3 tools/make_boot_rom.py <out>
python3 hardware/void_zero_processor/tools/area_budget.py <lib> <lef dir> results/ihp_synth results/vzp1_area_budget.json
```
