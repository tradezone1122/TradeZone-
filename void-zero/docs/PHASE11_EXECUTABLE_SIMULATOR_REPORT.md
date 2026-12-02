# PHASE 11 — Executable Compute Simulator: Report

> **Every timing, cycle, utilization and bandwidth number in this report is SIMULATED** (an architecture model replaying
> real execution traces). The only MEASURED numbers are the CPU wall times of the same runs, used to check the model.
> No VOID hardware exists. Raw data: `results/phase11/sim_programs.json`, `results/phase11/sweep.json`.

## 1. What was built
| Part | File | Status |
|---|---|---|
| Execution trace in the runtime (one record per executed instruction incl. each expert's region; operands, rows, weight shape/dtype/bytes, expert, context) | `src/vz_rt.c` (`vz_rt_trace_enable/read`), `tools/vz_lib.py` (`Runtime.trace_*`) | IMPLEMENTED AND TESTED |
| Cycle-aware architecture model: QMV lanes/arrays, F32 MAC rate, weight banks (capacity, bandwidth), activation broadcast + result gather over a NoC (hops ~ √tiles), DMA for non-resident weights (runs ahead of use), vector units, attention units with KV bandwidth, ordered reduction unit, expert groups, per-instruction issue, per-dispatch sync tokens, list scheduling with register dependencies and resource timelines | `tools/void_sim/sim.py` | PROTOTYPE (SIMULATION) |
| Runner: real VOID LANG programs → runtime (functional, compared with the engine) → traces → simulator | `tools/void_sim/run_programs.py` | IMPLEMENTED AND TESTED |
| Sensitivity sweep (one resource changed at a time) | `tools/void_sim/sweep.py` | IMPLEMENTED |
| Backend registry: CPU reference, NDP (emulated), FPGA (declared, refuses: no device) | `vz_rt_backend_info`, `vz_rt_set_backend` | IMPLEMENTED AND TESTED |
| Tests | `tests/test_void_sim.py` (5) | PASS |

**Functional vs timing split (honest description):** the numerical results come from executing the real program with
the CPU reference kernels (so they are exact and compared with the engine); the simulator models *when* each operation
would complete on the proposed hardware. It does not re-implement the arithmetic in a hardware model — that is the job of
RTL simulation (docs/PHASE11_ARCHITECTURE_SPEC.md §6).

## 2. Programs executed and simulated (OLMoE decode/prefill, OLMo, Qwen2; 64-token prefill, 16 decode steps)
| Program | Correct vs engine | Measured CPU decode (ms/token) | Preset | SIMULATED decode ms/token | SIMULATED tok/s | SIMULATED prefill ms/token | MAC util | Bank BW util | Weight GB/s needed | Idle tile-cycle share | Main limiter |
|---|---|---|---|---|---|---|---|---|---|---|---|
| olmoe | True | 44.9 | cpu4_calibration | 52.113 | 19 | 35.900 | 0.225 | 0.289 | 14 | 0.04 | bank |
| olmoe | True | 44.9 | fpga_hbm_32t | 3.709 | 270 | 1.729 | 0.260 | 0.422 | 195 | 0.40 | bank |
| olmoe | True | 44.9 | void_pim_128t | 0.653 | 1532 | 0.185 | 0.111 | 0.270 | 1106 | 0.66 | bank |
| olmo | True | 47.2 | cpu4_calibration | 71.711 | 14 | 35.723 | 0.163 | 0.296 | 14 | 0.01 | bank |
| olmo | True | 47.2 | fpga_hbm_32t | 3.513 | 285 | 1.357 | 0.274 | 0.627 | 289 | 0.10 | bank |
| olmo | True | 47.2 | void_pim_128t | 0.345 | 2897 | 0.093 | 0.209 | 0.718 | 2942 | 0.10 | bank |
| qwen2 | True | 20.2 | cpu4_calibration | 20.296 | 49 | 11.984 | 0.243 | 0.286 | 14 | 0.05 | bank |
| qwen2 | True | 20.2 | fpga_hbm_32t | 1.005 | 995 | 0.491 | 0.403 | 0.600 | 277 | 0.14 | bank |
| qwen2 | True | 20.2 | void_pim_128t | 0.106 | 9477 | 0.035 | 0.288 | 0.643 | 2633 | 0.20 | bank |

Presets (all assumptions in `tools/void_sim/sim.py`): `cpu4_calibration` = this VM's CPU in the same model (rates from
measurements); `fpga_hbm_32t` = 32 tiles at 300 MHz on ~460 GB/s HBM (**board figure UNVERIFIED**, docs/PHASE12);
`void_pim_128t` = 128 tiles at 1 GHz with 32 B/cycle near-bank reads (4 TB/s internal), 8 GB on chip (design point of
docs/15).

## 3. Model check against measured hardware (the CPU)
- olmoe: cpu4_calibration SIMULATED 52.1 ms/token vs MEASURED 44.9 ms/token -> model error +16%
- olmo: cpu4_calibration SIMULATED 71.7 ms/token vs MEASURED 47.2 ms/token -> model error +52%
- qwen2: cpu4_calibration SIMULATED 20.3 ms/token vs MEASURED 20.2 ms/token -> model error +1%

The model reproduces Qwen2 and is within +16% for OLMoE, but **over-predicts OLMo by +52%** (OLMo's large dense MLP
matrices, 8192×2048, run closer to peak on the real CPU than the single `kernel_efficiency=0.3` assumes). Conclusion:
the timing model is a useful first-order tool, **not** a precise predictor; absolute numbers for the hypothetical
presets carry at least this uncertainty.

## 4. Sensitivity (OLMoE decode, speed-up when one resource changes)
| Preset | baseline | bank_bw_x2 | lanes_x2 | noc_x2 | issue_sync_div10 | attention_x2 | vector_x2 | capacity_div4 | efficiency_1.0 |
|---|---|---|---|---|---|---|---|---|---|
| fpga_hbm_32t | 1.00× | 1.43× | 1.00× | 1.03× | 1.01× | 1.04× | 1.00× | 1.00× | 1.35× |
| void_pim_128t | 1.00× | 1.85× | 1.00× | 1.02× | 1.01× | 1.01× | 1.00× | 0.56× | 1.22× |

## 5. What the simulation says (SIMULATED, under the stated assumptions)
1. In every preset, decode time is dominated by **weight-bank bandwidth** (91–98% of the critical time); doubling the
   compute lanes changes nothing; doubling bank bandwidth gives 1.4–1.85×.
2. On the 128-tile memory-centric point, OLMoE leaves **66% of tile-cycles idle**: only 8 experts are active per layer
   but there are 16 expert groups — expert dispatch/placement, not compute, limits utilization.
3. When the model does not fit in on-chip banks (capacity ÷4), the PIM point becomes 1.8× slower: capacity is as
   important as bandwidth for the memory-centric approach.
4. Issue/synchronization overhead (per instruction, per dispatch) is ≈1% of time at these design points — the
   tensor-level ISA keeps decode overhead small.
5. Simulated decode: OLMoE 3.7 ms/token (FPGA-class), 0.65 ms/token (PIM point); these are **not** claims about any
   hardware — see the bottleneck analysis and the risks in the architecture spec.
