# VOID ZERO — FINAL BLOCKERS

A blocker is something that **cannot be done in this environment** (a cloud VM: 4 vCPU Xeon, 15 GB RAM, 252 GB
virtual disk with ~6 GB free, no GPU, no FPGA, no power counters). Software work that *can* be done here is not a
blocker; it is listed in `docs/FINAL_ROADMAP.md`. Nothing has been purchased; every item below is the owner's decision.

## 1. Hardware / external requirements
| # | Requirement | What it unblocks | Blocked items (docs/FINAL_FEATURE_MATRIX.md) | Decision owner |
|---|---|---|---|---|
| B1 | **FPGA board** (preferably with HBM, or DDR4) **+ the vendor's implementation tools** | place & route, timing, bitstream; `VZ_BK_FPGA`; the first VOID hardware measurement (tokens/s, bytes/s); simulator calibration on hardware | Runtime FPGA backend; FPGA implementation; objective A on hardware | owner |
| B2 | **Network access to FPGA vendor documentation** | replacing the UNVERIFIED board specifications in docs/PHASE12 | board choice for B1 | owner / environment |
| B3 | **Fast storage ≥ 1.6 TB** (the planned 5 TB external SSD) attached to the machine, plus approval of its mount path | 5 TB SSD acceptance test (docs/10C); any model larger than local disk, e.g. Kimi K3.1 Pro (1 561 GB) | 5 TB acceptance; Kimi execution | owner |
| B4 | **A machine with an NVIDIA GPU** — only to *measure the reference*, never to run VOID | NVIDIA comparison (`tools/vz_nvidia_bench.py`, preflight ready) | comparison with NVIDIA; objective B | owner (the owner does not want to buy a GPU: this stays BLOCKED unless access is arranged) |
| B5 | **Power measurement** (board sensors, a power meter, or a VM with RAPL) | energy per token | energy | owner |
| B6 | **VOID hardware** (after B1: an FPGA prototype; later silicon) | objectives A and B on VOID hardware | both final objectives | owner |
| B7 | **Silicon path**: design team, PDK, EDA licences, tape-out funding | a physical VOID processor | physical processor | owner |

## 2. Resource limits of this machine (not code defects)
| Limit | Effect | Handled how |
|---|---|---|
| 6 GB free disk (after the phase-17 model files) | storage tools refuse writes that would leave < max(1 GiB, 5 %) free | the policy is unchanged; tests now state an explicit 512 MiB margin (≥ 256 MiB floor) — 21/21 PASS. No model file was deleted |
| 15 GB RAM | Yosys cannot synthesise the flat 4-tile cluster | estimated as the sum of synthesised blocks |
| shared CPU | timing measurements vary between runs | ≥ 5-run protocol, ranges reported, interleaved re-measurement |

## 3. Not blockers (can be done here; see the roadmap)
Done since the final audit: pipelined fp32 epilogue (H1.1), epilogue through the NoC (H1.2), generic AXI board wrapper
(H1.3), FPGA flow templates (H1.5), `VZ_BK_FPGA` code against a MOCK device (H1.6), batched decoding (S1).
Still to do here: Q8 lane, vector / attention / router RTL, VZX sequencer, expert-parallel modelling in the simulator, MXFP4 import and kernel, linear / MLA / sparse attention
instructions, coverage-guided fuzzing, ThreadSanitizer audit.
