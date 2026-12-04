# H1.4 — FPGA board requirements for the first VOID hardware measurement

**Status: requirements derived from this repository's own measurements and estimates. No board is chosen, none was
bought, and no vendor specification is quoted** (vendor sites are not reachable from this environment: docs/PHASE12,
blocker B2). Every number below is labelled with where it comes from. The choice itself is the owner's decision.

## 1. What has to run on the board (milestone H1)
`rtl/vz_axi_tile.sv` — one VOID tile (4 Q4 lanes, on-tile pipelined fp32 epilogue, EPI = 2) behind a generic AXI4-Lite /
AXI4-Stream wrapper — computing real OLMoE matrices, bit-exact against `tools/vz_hdl.py epilogue_ref`, driven by the
`VZ_BK_FPGA` runtime backend (`src/vz_fpga.c`; today only its MOCK model runs). Later steps (roadmap 4–5) need
external memory for resident weights.

## 2. Requirements
| # | Requirement | Value | Source |
|---|---|---|---|
| R1 | Logic for one wrapped tile | ≥ ~46 k LUT, ~7 k FF, 128 BRAM36-class blocks (+ 84 LUTRAM 64×8), 26 DSP | Yosys `synth_xilinx -family xcup` ESTIMATE, `results/h1/hdl/synth_xcup_vz_axi_tile.txt` (no P&R) |
| R2 | Logic for the 4-tile cluster | ≈ 4 × R1 + NoC ≈ 185 k LUT, ~500 BRAM36 | sum of synthesised blocks (docs/HARDWARE_DESIGN.md), ESTIMATE |
| R3 | Headroom for vendor IP (PCIe DMA, clocking, memory controller) and routing | keep tile logic ≤ ~50–60 % of the device | engineering margin (assumption, to be revisited after the first P&R) |
| R4 | On-chip RAM | ≥ 4.5 MB block RAM for 4 tiles (256 KB weight banks + activations + results per tile, plus metadata) | `rtl/vz_tile.sv` parameters (BANK_AW = 11, 4 lanes × 32 B) |
| R5 | External memory, capacity | ≥ 4.0 GB to hold OLMoE-1B-7B Q4 resident (8 GB+ to leave room for KV and a second model) | MEASURED file size `olmoe-1b-7b-q4.vzm` |
| R6 | External memory, bandwidth | ≥ 0.72 GB/s per decoded token/s of OLMoE (e.g. ≥ 72 GB/s for 100 tok/s); HBM-class for > 300 tok/s | MEASURED bytes/token (docs/PHASE12 §2) |
| R7 | Host link | PCIe DMA with AXI4-Stream (or AXI-MM + converter) and an AXI4-Lite BAR; MSI/MSI-X for `irq`; ≥ 0.3 MB/token of host traffic | MEASURED emulated-NDP traffic 0.26 MB/token |
| R8 | Clock | any; a target is set only after timing analysis. The design has ≤ 1 fp32 multiply or one adder stage per register path (H1.1; longest register path 32 cells vs 124 before) | `results/h1/hdl/ltp_regcut_*.txt`, logic depth ESTIMATE, not timing |
| R9 | Tools | the vendor's synthesis / P&R / bitstream tools with a licence covering the chosen device; a Linux driver for the PCIe DMA IP | blocker B1 |
| R10 | Measurement | board power sensors or an external meter (energy per token, B5); a free PCIe slot with adequate cooling in the host | blocker B5 |
| R11 | Linux host | a distribution/kernel supported by the DMA driver; root access to load it | — |

## 3. Classes of boards that would meet R1–R11 (no model named, no price quoted)
* **Data-centre accelerator card with HBM** (16 GB+): meets R5/R6 for all three models; the class assumed in
  docs/PHASE12 (its specifications are still UNVERIFIED there).
* **PCIe development board with DDR4** (8 GB+): meets R1–R5 and R7; R6 limits decode speed to the DDR bandwidth —
  adequate for the H1 gate (bit-exactness + measured cycles), not for a throughput comparison.
* **SoC FPGA board with an embedded CPU** (AXI from the CPU instead of PCIe): meets the H1 gate if R1/R4 fit; R6/R7
  are usually lower.

## 4. Verification checklist before purchase (owner)
1. Device resources ≥ R1 (one tile) and preferably ≥ R2 (four tiles) from the vendor datasheet.
2. Memory type, capacity and bandwidth from the board datasheet (R5, R6).
3. PCIe DMA IP and Linux driver availability for the tool version (R7, R9, R11).
4. Tool licence cost and the devices it covers (R9).
5. Power measurement possibility (R10).
6. Board availability and price (not verifiable here).
Each item replaces an UNVERIFIED entry of docs/PHASE12 once checked against the vendor's own documents.

## 5. What happens after the board arrives (H1.5 → H1.7)
`fpga/README.md` (templates: constraints, Vivado / Quartus scripts, `sources.f`) → board top (PLL, reset synchroniser,
PCIe DMA IP, `vz_axi_tile`) → P&R with a stated clock → real driver behind `vz_fdev_open()` (the MOCK model's
register-level calls are the contract) → `tests/test_fpga_backend.py` on the real device → measured cycles per row vs
the HDL simulation (1068 cycles for 128 rows × 32 groups) → recalibrate `tools/void_sim` (H1.7).

## 6. engine2 board wrapper (Q4, 2026-12-04) — requirements for the full VZX-H v2 engine
The integration target is now `rtl/vz_engine2_axi.sv` (engine2 = sequencer + VPU SIMD + attention + MoE + QMV unit +
DMA), not only `vz_axi_tile`. Verified in HDL simulation only (`tests/test_fpga_board_engine2.py`: the full program
bit-exact through AXI-Lite on the default and all-options builds; error reporting; busy-write refusal). **No synthesis
with vendor tools, no place & route, no timing, no board run.**

### 6.1 Interfaces the board top must provide
| port | protocol | width | connect to |
|---|---|---|---|
| `s_*` | AXI4-Lite slave, 12-bit address | 32 | host BAR (PCIe DMA IP AXI-Lite master) or SoC CPU |
| `mw_*` | AXI4 read-only master, INCR bursts ≤ 16 beats, no 4 KB crossing, 64-bit address | `QWDW` (256 / 512) | quantised weight image in board memory |
| `md_*` | AXI4 read/write master, same burst rules, byte strobes | `DDW` (32 / 64 / 128 / 256 / 512) | embedding / router / activation image in board memory |
| `irq` | level, high while `IRQ_STAT & IRQ_EN` | 1 | PCIe MSI / SoC interrupt controller |
| `aclk`, `aresetn` | one clock domain, active-low reset | — | PLL / reset synchroniser in the board top |

Register map (offsets in the 4 KB window): 0x000 ID `0x565A0003` (v3 = v2 + 0x070 START_PC), 0x004 CAPS, 0x008 CTRL (START / CLR),
0x00C STATUS, 0x010–0x030 counters (PC, executed, cycles, VPU / QMV / DMA / attention cycles, QMV beats, max
outstanding), 0x034 IRQ_EN, 0x038 IRQ_STAT (W1C), 0x040 MEM_ADDR, 0x044 MEM_DATA (auto-increment; SLVERR while busy),
0x048 IMEM_ADDR, 0x04C–0x058 IMEM_D0..D3 (D3 commits one 128-bit instruction), 0x060–0x06C W_BASE / D_BASE (64-bit
board addresses added to the engine's 32-bit port addresses).

### 6.2 Memory sizes (from the full-model runs; HDL-SIM / CPU facts, not board measurements)
| model | on-chip data memory (`AW`) | weight image (`mw_*`) | data image (`md_*`) |
|---|---|---|---|
| test programs (`tests/test_fpga_board_engine2.py`) | 2^18 words = 1 MB | < 1 MB | < 1 MB |
| Qwen2.5-0.5B (5 positions) | 2^19 words = 2 MB | ≈ 823 MB total external image | (included) |
| OLMoE-1B-7B | 2^22 words = 16 MB (2,643,136 words used: routers + KV) | 3,890,774,080 B | 420,479,040 B |

Consequences for the board (R4 / R5 of §2 extended):
* **On-chip memory:** the data memory is one array of `2^AW` 32-bit words with L-way banked access. 2 MB (Qwen) needs
  block RAM / UltraRAM of that order **plus** the QMV tile banks and the instruction memory; 16 MB (OLMoE) exceeds the
  on-chip RAM of most single devices — that build either needs a device with very large on-chip RAM (check the
  datasheet) or a change that moves the KV cache / router tables to board memory through the DMA (an architecture
  change, not done).
* **Board memory:** ≥ 1 GB for Qwen2.5-0.5B, ≥ 8 GB for OLMoE (4.3 GB of images + host buffers). Both images sit in
  their own 64-bit windows (`W_BASE`, `D_BASE`), so one 4 GB+ DDR4 / HBM space is enough if the interconnect maps both.
* **Bandwidth:** HDL simulation shows 42.5 weight bytes per cycle on the QMV phases (512-bit port, 8 outstanding bursts,
  testbench latency 100). At a clock *f* the port asks for ≈ 42.5 × *f* B/s (e.g. 8.5 GB/s at 200 MHz). Whether a
  given board's memory sustains this is a measurement for the board, not a claim made here.

### 6.3 Toolchain
* **Supported (scripts present, never run):** AMD Vivado non-project flow — `fpga/vivado/build_engine2.tcl.template`
  with `fpga/sources_engine2.f` and `fpga/constraints/vz_engine2_axi.xdc.template`. The RTL is plain
  SystemVerilog-2012 (no vendor primitives), so Intel Quartus is possible with `fpga/quartus/` adapted; not prepared.
* **Licence (owner decision):** devices large enough for engine2 at L = 16 are generally outside the free
  (WebPACK / Standard) device lists; a paid licence or a vendor evaluation licence may be needed. Not purchased.
* **Open-source flow:** Yosys is used here only for resource ESTIMATES (`rtl/synth_a.sh`, `synth_xilinx -family xcup`,
  small parameters). Open-source place & route for UltraScale+ devices of this size is not production-ready; it is not
  offered as the supported flow.
* **Simulation:** Verilator 5 / Icarus Verilog (the repository's tests); no vendor simulator needed.

### 6.4 Bring-up order on a board (after purchase approval)
1. Out-of-context synthesis of `vz_engine2_axi` with the chosen parameters (template, `<top> = vz_engine2_axi`) → real
   LUT / FF / BRAM / URAM / DSP and timing at a stated clock.
2. Board top: PCIe DMA IP (AXI-Lite master → `s_*`), memory controller(s) + AXI interconnect (`mw_*`, `md_*`), PLL,
   reset synchroniser, `irq` → MSI.
3. Host driver: the same register sequence as `rtl/tb/tb_engine2_axi.sv` (ID check, bases, MEM / IMEM load, START,
   STATUS / irq, counters, MEM read-back).
4. Re-run the bit-exact tests on the board (memory compared with `tools/vz_a5.py seq2_exec`), then measure cycles,
   clock, bandwidth and power (R10) — the first hardware numbers of the project.
