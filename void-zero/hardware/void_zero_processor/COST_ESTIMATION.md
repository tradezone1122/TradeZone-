# VOID ZERO PROCESSOR — Cost estimation by phase

Rules applied:
* No software-developer cost: the owner develops the software with AI tools.
* FPGA prices are **not** the processor's manufacturing cost.
* Each line is either **PUB** (published price, link in `FABRICATION_TECHNOLOGY_COMPARISON.md`), **QUOTE** (vendor
  price on request; no number given), or **ESTIMATE** (an engineering range with no published source, to be replaced
  by quotes).
* Currencies are as published; no conversion applied.

## Phase 1 — FPGA prototype (first physical hardware)
| Item | Cost | Label |
|---|---|---|
| Kria KV260 starter kit (control CPU + 1 small engine) | $249 MSRP, power supply extra | PUB |
| or VCU118 (Virtex UltraScale+ VU9P; CPU + several engines) | $14,995 | PUB |
| Vivado tools | free edition for the smaller devices; the larger kits ship with a device-locked licence — verify per kit | QUOTE / verify |
| cables, PSU, SD cards, NVMe adapter | $100–500 | ESTIMATE |
| **phase total** | **≈ $350 (KV260 path) to ≈ $15,500 (VCU118 path)** | |

## Phase 2 — first silicon test chip VZP-1 (MPW, IHP SG13G2 130 nm)
| Item | Cost | Label |
|---|---|---|
| fabrication, 10 mm² minimum billed | €62,050 (discounted) – €73,000 (standard) | PUB |
| EDA tools | €0 with the open flow (Yosys, OpenROAD, KLayout, Magic / Netgen) on the open PDK | PUB (open source) |
| packaging of the MPW dies | QUOTE (MPW services offer standard packages) | QUOTE |
| test board (4–6 layer PCB + FPGA companion for DRAM emulation + assembly, 5 boards) | $3,000–15,000 | ESTIMATE |
| lab equipment (bench supply, oscilloscope, logic analyser) if not owned | $2,000–10,000 | ESTIMATE |
| physical design / sign-off contractor (optional; not software) | QUOTE | QUOTE |
| **phase total (without contractor)** | **≈ €62k–73k + $5k–25k + packaging quote** | |

## Phase 3 — VZP-2 engineering samples (28 nm-class MPW)
| Item | Cost | Label |
|---|---|---|
| MPW fabrication, die area A mm² (A from P&R; 20–40 mm² is an assumption) | Europractice TSMC 28HPC+ minimum block €7,969–9,169 + add-ons per 0.1 mm²; aggregator range €12k–14k / mm² → about €240k–560k for 20–40 mm² at the aggregator rate | PUB × assumption |
| LPDDR5X controller + PHY licence | QUOTE | QUOTE |
| PCIe Gen4 controller + PHY licence | QUOTE | QUOTE |
| commercial EDA (synthesis, P&R, STA, sign-off) for 28 nm | QUOTE | QUOTE |
| package substrate design + module assembly NRE | QUOTE (flip-chip substrate NRE is the main package cost driver) | QUOTE |
| LGA compression socket tooling | QUOTE | QUOTE |
| motherboard prototype (10–12 layer, 5 boards, assembly) | $10,000–40,000 | ESTIMATE |
| **phase total** | **≈ €0.25M–0.6M fabrication + IP / EDA / package quotes** (IP and EDA are expected to dominate) | |

## Phase 4 — production (full mask)
| Item | Cost | Label |
|---|---|---|
| 28 nm mask set | $1M–3M | PUB (industry guides) |
| all-in tape-out at mature nodes (masks, IP, EDA, verification, first wafers) | $2M–15M | PUB (industry guide range) |
| per-unit cost | die cost = wafer price ÷ good dies per wafer (needs die area and yield) + substrate + 32 GB LPDDR5X + assembly + test | formula; needs quotes |
| motherboard per unit | BOM in `BILL_OF_MATERIALS.md` + assembly | ESTIMATE after BOM pricing |

## Summary by kind of cost
| Kind | Phase 1 | Phase 2 | Phase 3 | Phase 4 |
|---|---|---|---|---|
| engineering design (hardware) | owner + AI; tools free | owner + AI; open flow free; optional contractor | commercial EDA + IP: QUOTE | same |
| chip fabrication | — | €62k–73k | €0.25M–0.6M (assumed area) | masks $1M–3M |
| prototype hardware (boards, packaging) | $350–15.5k | $5k–25k + packaging | $10k–40k + substrate / socket NRE | — |
| volume production | — | — | — | per-unit formula above |

**Cost of the first real chip (directive question 10):** about **€62,000–73,000** fabrication for a 10 mm² IHP
130 nm MPW test chip (PUB), plus packaging (quote) and about $5k–25k of boards and equipment (estimate). The
product-class 28 nm chip starts at about €0.25M–0.6M of MPW fabrication, plus IP and EDA licences that only quotes
can price.
