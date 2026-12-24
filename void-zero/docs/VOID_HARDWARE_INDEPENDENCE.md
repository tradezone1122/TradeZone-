# VOID Hardware Independence

## 1. What exists

* **Hardware-independent interface**: a VOID program (VZX / VZX-H) is separate from its backend; `src/vz_rt.c`
  runs it on CPU, NDP (simulated near-data device) or FPGA (MOCK device until a board exists). TESTED (CPU).
* **CPU path** for every model and every test: the development and fallback path. No GPU, no CUDA anywhere.
* **RTL** (SystemVerilog): engine2 with QMV, VPU, attention, DMA; multi-engine top over a VC mesh; ECC, MBIST.
  HDL-SIM bit-exact on real weights; parts FORMAL; SYNTH-EST from Yosys. **Not** on an FPGA or chip.

## 2. VOID 1600: logical vs physical (audit of the implementation)

| Question | Answer from the code |
|---|---|
| Logical software workers | 1–1600 logical workers in `tools/vz_parallel_exec.py`; each owns a fixed weight shard (weight-stationary) |
| Physical execution units | today: CPU threads; in RTL: engines on the mesh (`rtl/vz_multi_engine2.sv`, 4 engines tested) |
| Scheduling | static round-robin, or dynamic pull from one queue ordered by estimated work (`sched="dynamic"`; RTL `vz_task_pull.sv`) |
| Distribution | input multicast to all workers; two dependency stages (w1/w3 then w2) with a gather between |
| Synchronisation | stage barrier; canonical reduction order kept → bit-identical results for 1–1600 workers (TESTED) |
| Failures | resume after interruption and fault recovery in the Kimi runtime (TESTED, CPU); a slow worker simply pulls fewer tasks |

1600 logical workers are **not** 1600 cores and are not claimed to give 1600×. The same pull scheduler is the plan for
VOID AI work (one logical task per file / check).

## 3. Memory hierarchy rule

SSD (NVMe) is storage, not working memory. Measured on this host: storage streaming ≈ 2.7 GB/s vs RAM ≈ 43.9 GB/s
(CPU, `tools/vz_project.py`). A model that does not fit in fast memory is bound by SSD bandwidth; this is never
presented as HBM-class speed.

## 4. Hardware recommendation (requirements, no prices; nothing bought)

**A. First real development setup (VOID AI + VOID Memory)**
* x86-64, 16+ cores, AVX-512 (engine has AVX-512 / AMX code paths), 128 GB DDR5 — room for a 7–14 B coder model at
  Q4, its KV cache, the indexes and parallel analysis workers.
* 2 × NVMe 4 TB (Gen4/Gen5): models / weights on one, work trees and project memory on the other.
* Linux. No GPU needed.

**B. Hardware track (first VOID silicon-like measurement)**
* One PCIe FPGA development board with ≥ 8 GB DDR4, PCIe host link, power sensors, plus the vendor's tool licence
  (requirements R1–R11 in `docs/H1_BOARD_REQUIREMENTS.md`). First goal: engine2 runs one VZX-H program on the board
  and matches HDL-SIM bit for bit.

**C. Large models (Kimi class), estimate (ARCH lower bounds)**
* ≈ 68.9 GB read per token after R1; ≈ 1.56 TB for all weights in unit memory.
* Weights on one PCIe 5.0 NVMe (~14 GB/s, PUB class): ≥ 4.9 s/token. Weights in ~400 GB/s memory (PUB: 12-channel
  DDR5 class): ≥ 0.17 s/token. Fast execution needs ≥ 1.6 TB RAM / HBM over one or more nodes, or VOID engines with
  that much local memory — not the 24 GB target machine.

## 5. BLOCKED here

FPGA place & route and board run (no board), ASIC (no PDK), energy measurement, any physical VOID hardware claim.
