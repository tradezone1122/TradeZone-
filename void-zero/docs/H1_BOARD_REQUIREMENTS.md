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
