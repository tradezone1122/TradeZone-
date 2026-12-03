# VOID ZERO — FINAL BLOCKERS

A blocker is something that **cannot be done in this environment** (a cloud VM: 4 vCPU Xeon, 15 GB RAM, 252 GB
virtual disk with ~4 GB free, no GPU, no FPGA, no power counters). Software work that *can* be done here is not a
blocker; it is listed in `docs/FINAL_ROADMAP.md`. Nothing has been purchased; every item below is the owner's decision.

## 1. Hardware / external requirements (numbering of the master directive §15)
| # | Requirement | What it unblocks | Prepared here (ready to run when available) | Decision owner |
|---|---|---|---|---|
| B1 | **Real FPGA board + the vendor's implementation tools** | place & route, timing closure, bitstream; `VZ_BK_FPGA` on hardware; first VOID hardware measurement; H1.7 recalibration | RTL (tile, lanes, VPU, engine, DMA, mesh), AXI wrapper, flow templates `fpga/`, MOCK-verified backend, recalibration tool | owner |
| B2 | **Verified specifications of the chosen board** (vendor documents) | board choice; replacing UNVERIFIED entries of docs/PHASE12 | requirements R1–R11 and checklist (docs/H1_BOARD_REQUIREMENTS.md) | owner |
| B3 | **The real Kimi K3.1 Pro checkpoint** (all 96 shards, 1 560 GB) on attached storage | Kimi conversion and execution test | adapter, tensor plan (497 172 tensors), header checks, MXFP4 repack, Kimi-shaped block test (docs/S5_KIMI_ADAPTER.md) | owner |
| B4 | **Access to an NVIDIA GPU** — only to measure the reference | reproducible NVIDIA comparison (LEVEL 11) | `tools/vz_nvidia_bench.py` (7-step preflight), `tools/vz_bench.py` comparison guard | owner (no purchase wanted) |
| B5 | **Real power measurement** (board sensors, power meter, or RAPL) | energy / J per token / perf per watt (LEVEL 10) | `tools/vz_bench.py` reads RAPL when present; never estimates from TDP | owner |
| B6 | **A real 5 TB external SSD** attached, with an approved mount path | 5 TB acceptance test (docs/10C); storage for B3 | external-storage code + virtual-device tests (loop device, disconnect / resume, corruption, space) | owner |
| B7 | **ASIC resources**: PDK, SRAM compiler, EDA licences, design team, tape-out and chip test | a VOID chip (LEVEL 8) | RTL + architecture review list of ASIC prerequisites (docs/ARCHITECTURE_REVIEW.md §11) | owner |

## 2. Resource limits of this machine (not code defects)
| Limit | Effect | Handled how |
|---|---|---|
| 6 GB free disk (after the phase-17 model files) | storage tools refuse writes that would leave < max(1 GiB, 5 %) free | the policy is unchanged; tests now state an explicit 512 MiB margin (≥ 256 MiB floor) — 21/21 PASS. No model file was deleted |
| 15 GB RAM | Yosys cannot synthesise the flat 4-tile cluster, nor the FP32 lane (out of memory at 12.8 GB, and under a 6 GB cap) | cluster estimated as the sum of blocks; FP32 lane recorded FAILED (memory) |
| shared CPU | timing measurements vary between runs | ≥ 5-run protocol, ranges reported, interleaved re-measurement |

## 3. Not blockers (can be done here; see docs/FINAL_ROADMAP.md)
Done here since the final audit: H1.1–H1.3, H1.5 templates, H1.6 (MOCK), H1.7 workflow, S1–S6, S8, H2–H9, architecture
review, end-to-end stack tests, benchmark framework. Still to do here: architecture follow-ups A1–A8 (A8 needs B7).
