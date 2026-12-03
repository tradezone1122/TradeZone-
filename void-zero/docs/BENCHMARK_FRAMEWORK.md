# VOID ZERO — Fair benchmark framework (`tools/vz_bench.py`)

**Labels:**
* **MEASURED**: the VOID runtime on this VM's CPU (4 vCPU Xeon, AVX-512 VNNI, 15 GB RAM). Not VOID hardware.
* **SIMULATED**: the architecture simulator.
* **BLOCKED**: not possible here, with the reason.

Records with different labels are never merged. `compare` refuses claims that are not supported.

## Rules (tested: `tests/test_bench.py`, 8 / 8 OK)
* **Process per thread count.** Each thread count runs in its own process, with `OMP_NUM_THREADS` set before the
  library loads.
* **Runs.** Run 0 is a warm-up and is reported separately. The N measured runs are reported as median and CV, never
  as a best run.
* **Accuracy.** It is measured in the same run: perplexity on two 128-token windows of `*_ppl1024.npy`, next to the
  speed. A speed number never appears without the model's accuracy.
* **Energy.** Power, J/token and perf/W are read only from a real counter (RAPL powercap). With no counter they are
  **BLOCKED** and never estimated from TDP.
* **Memory bandwidth.** It is reported only when the engine counted bytes. With resident weights (RAM mode) the counter
  is 0, so it is reported as **NOT_REPORTED**.
* **`compare A B`.**
  * A performance comparison needs the same model file, the same precision and the same prompt / generation lengths.
  * A statement about VOID hardware (against NVIDIA or anything else) needs a MEASURED VOID-hardware record, which
    does not exist.

## Results (MEASURED, `results/bench/{qwen,olmoe}.json`)
**Setup:** 64-token prompt, 32 generated tokens, 3 runs plus a warm-up, median.

| Model (file) | Threads | Decode tok/s (CV) | Inter-token latency | TTFT (64 tok) | End-to-end tok/s | RSS | PPL | Scaling efficiency |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B q4mix | 1 | 16.2 (4.5%) | 61.9 ms | 1.45 s | 9.1 | 1.02 GB | 21.68 | 1.00 |
| | 2 | 26.7 (17.6%) | 37.4 ms | 0.48 s | 19.1 | 1.02 GB | 21.68 | 0.83 |
| | 4 | 45.7 (12.0%) | 21.9 ms | 0.27 s | 33.2 | 1.02 GB | 21.68 | 0.71 |
| OLMoE-1B-7B q4aw | 1 | 7.6 (16.7%) | 132.4 ms | 2.99 s | 4.5 | 4.19 GB | 15.73 | 1.00 |
| | 2 | 14.8 (5.9%) | 67.6 ms | 1.54 s | 8.5 | 4.19 GB | 15.73 | 0.98 |
| | 4 | 18.3 (7.7%) | 54.6 ms | 0.98 s | 11.8 | 4.19 GB | 15.73 | 0.61 |

**Not reported or BLOCKED:**
* Power, J/token and perf/W: **BLOCKED** (no RAPL in this VM, B5).
* Memory bandwidth: **NOT_REPORTED** (resident weights).
* FPGA: **BLOCKED** (B1).
* NVIDIA: **BLOCKED** (B4).

**Observations (MEASURED):**
* **PPL.** It is identical across thread counts, so the parallel kernels are deterministic in result.
* **Variance.** The CV at 2 threads (17.6% for Qwen) shows the noise of a shared VM. That is why the median and CV
  are given, not a single number.
* **First-run failure.** The first benchmark run FAILED: the perplexity windows were past the end of the file. The bug
  was in the tool. The run is kept as evidence in `results/bench/failed_run1/`.

## Simulated, for context only (`other_backends.sim`, from `results/s2/sim_programs_s2.json`)
These are **SIMULATED: not measured hardware**. They come from the Q4 VZM trace (not Q4-AW / q4mix), so they are not
comparable row-for-row with the table above.

| Simulated preset | Qwen tok/s | OLMoE tok/s |
|---|---|---|
| `cpu4_calibration` | 49.3 | 19.2 |
| `cpu4_kernel_curve` | 46.9 | 18.1 |
| `fpga_hbm_32t` (an FPGA that does not exist) | 995 | 270 |

## Guard demonstration
`python3 tools/vz_bench.py compare results/bench/qwen.json results/bench/olmoe.json` gives:
* performance comparison meaningful: **False** (different model files / precisions);
* statement about VOID hardware allowed: **False** (no MEASURED VOID hardware record).
