# VOID ZERO PROCESSOR — Fabrication technology comparison

Prices are **PUB** (published, with link, checked 2026-12-24) or marked as needing a quote. Nothing has been ordered
(project rule: no purchases without the owner's approval).

## 1. Options (directive §8)

| Option | What you get | Cost class | Time | Risk | Role |
|---|---|---|---|---|---|
| **FPGA prototype** | the RTL running on real hardware at tens–hundreds of MHz; real DRAM via the board's memory controller IP | board $249 (Kria KV260) to $14,995 (VCU118) — PUB | weeks | low; repeatable | **step 1**: first PHYSICAL results, bring-up of firmware + runtime |
| **Open-source RISC-V CPU integration** | a Linux-capable application CPU without designing one | licence review only; no fee for permissive cores | months | integration + verification effort | needed for VZP-2 (`CPU_ARCHITECTURE.md` §3) |
| **ASIC via MPW shuttle (mature node)** | real silicon of a small test chip, shared mask cost | IHP SG13G2 130 nm: €7,300 / mm² (standard) or €6,205 / mm² (discounted), minimum 10 mm² billed → €62,050–73,000 — PUB | 6–12 months incl. packaging | first silicon; open PDK + open flow possible | **step 2**: VZP-1 test chip |
| **ASIC via MPW (28 nm-class)** | silicon in a node fit for the product | TSMC 28HPC+ via Europractice (2027 list): €7,969 (EU) / €9,169 (non-EU) for the minimum block, add-ons per 0.1 mm² — PUB; aggregators quote €12,000–14,000 / mm² for 28 nm — PUB (secondary) | 9–15 months | needs commercial EDA + licensed PHY IP (quote-only) | **step 3**: VZP-2 engineering samples |
| **Full-mask ASIC** | production wafers | mask set 28 nm ≈ $1M–3M; 65 nm ≈ $0.5M–1M; all-in tape-out at mature nodes $2M–15M — PUB (industry guides) | 12–24 months | high; one re-spin doubles the cost | **step 4**: production |
| **Multi-die / chiplet** | scale engines across dies | die-to-die PHY IP + advanced packaging: quote-only | — | highest | later generation (> 16 engines) |
| **SoC integration (single die)** | CPU + engines + memory controller + I/O on one die | as the ASIC rows | — | — | chosen architecture for VZP-1 / VZP-2 |

## 2. Recommendation
1. **Start with an open-source / own RISC-V CPU plus the VOID engines, on an FPGA.** The control CPU used now is
   written for this project (`vz_rv32_core`). The Linux application CPU should be an existing open-source core
   after licence review, not a new design: designing a Linux-class CPU is years of work and is not where VOID ZERO is
   different.
2. **First silicon at a mature node through an MPW shuttle (IHP SG13G2 130 nm)**:
   * the PDK and standard cells are open-source, so the open flow (Yosys + OpenROAD) can be used without EDA licence
     fees;
   * the minimum billed area (10 mm²) fits the control CPU + 1–2 engines with reduced SRAM;
   * it proves the RTL, the DFT and the bring-up before any expensive node.
   * The sky130 mapping done this phase (`tools/synth_sky130.sh`) is the same kind of flow.
3. **Product silicon (VZP-2) at 28 nm-class**, first on an MPW for engineering samples, then full mask only when
   the samples pass. The LPDDR5X and PCIe PHYs at that node are licensed IP; their quotes decide the budget.
4. **Do not start at the newest nodes.** Mask and IP costs rise steeply, and the design is memory-bandwidth bound
   (`AI_PROCESSING_ENGINE.md` §3). A faster node does not raise DRAM bandwidth.

Sources:
[Europractice 2025 schedule and prices](https://europractice-ic.com/schedules-prices-2025/),
[Europractice 2027 schedule and prices](https://europractice-ic.com/schedules-prices-2027/),
[IHP MPW schedule & price list](https://www.ihp-microelectronics.com/services/research-and-prototyping-service/mpw-prototyping-service/schedule-price-list),
[VLSIShuttle MPW cost estimation (secondary)](https://www.vlsishuttle.com/en/mpw/mpw-cost-estimation),
[Silicon Analysts — fabless tape-out cost guide](https://siliconanalysts.com/analysis/fabless-startup-tapeout-cost-guide),
[SemiAnalysis — the dark side of the semiconductor](https://newsletter.semianalysis.com/p/the-dark-side-of-the-semiconductor),
[AMD VCU118](https://www.amd.com/en/products/adaptive-socs-and-fpgas/evaluation-boards/vcu118.html),
[AMD Kria KV260](https://www.amd.com/en/products/system-on-modules/kria/k26/kv260-vision-starter-kit.html),
[AMD VCK190](https://www.amd.com/en/products/adaptive-socs-and-fpgas/evaluation-boards/vck190.html),
[Synopsys LPDDR4 multiPHY (28 nm availability)](https://www.synopsys.com/designware-ip/interface-ip/ddr/lpddr4-multiphy.html),
[Cadence LPDDR4/DDR4 PHY on TSMC 28HPC](https://community.cadence.com/cadence_blogs_8/b/ip/posts/cadence-ports-lpddr4-ddr4-combo-phy-to-tsmc-28hpc-to-serve-rapid-adoption-in-consumer-products).
