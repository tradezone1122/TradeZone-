# S2 — Expert-parallel execution in the cycle-aware simulator

**Label:** everything the simulator outputs is SIMULATED. The only MEASURED numbers here are CPU wall times and
CPU kernel microbenchmarks. Nothing here is VOID hardware.

## The defect
In phase 17 the `cpu4_kernel_curve` preset over-predicted OLMoE decode by **+26 %**. The cause was known from the
code, not found by fitting. The VOID runtime runs the experts of one dispatch **in parallel, one expert per thread,
each with a single-threaded kernel** (`vz_rt.c` `op_dsp`, `VZ_RT_PAR_T` = 128). The simulator instead ran all experts
one after another on all four "tiles", each with the 4-thread row-parallel kernel cost.

## What changed (tools/void_sim)
| Piece | What |
|---|---|
| `src/vz_compute_bench.c` `conc` mode | n threads at once, each calling the kernel single-threaded on its own part of a cold pool (the runtime's expert-parallel situation). Prints the per-call time of one thread under that contention. |
| `measure_cpu.py` | Measures this host's whole curve in one run: per-dtype size table (T = 1, all threads), T ratios, and the contention table `conc_us[dtype][shape][n][T]` for the expert shapes 1024×2048 / 2048×1024 (Q4, Q8). Output: `results/s2/cpu_kernel_curve.json`. |
| `sim.py` | `Arch.expert_parallel` / `par_t`. In `Sim.dispatch_expert_parallel`, experts are assigned in expert order to the earliest-free worker (OpenMP `schedule(dynamic,1)`). Each expert's matmuls cost the measured single-thread time under min(workers, experts) concurrent threads, its element-wise work runs on one worker, and the ordered reduction follows. If T > `par_t`, or the dispatch has one expert, the old serial path is used, as in the runtime. `load_curve`, `conc_us`, `host_presets`. |
| `run_programs.py` | `--curve` adds the presets `cpu4_curve_host` (new curve, no EP) and `cpu4_expert_parallel` (new curve + EP). `--repeat` measures the CPU runs several times and keeps all of them. |

**No fitting.** Only kernel microbenchmarks enter the curve. The model-level times are used afterwards only to check it.

**Host change.** The session runs on a different CPU from phase 17 (Xeon @ 2.30 GHz, 504 MiB L3). So the curve and the
reference model runs were both re-measured on this host, in the same session.

## Result (decode ms/token, 16 steps after a 64-token prefill; `results/s2/sim_programs_s2.json`)
| Model | MEASURED CPU, 3 runs (median) | `cpu4_kernel_curve` (phase-17 curve) | `cpu4_curve_host` (this host, no EP) | **`cpu4_expert_parallel`** |
|---|---|---|---|---|
| OLMoE-1B-7B | 40.6, 43.1, 45.3 (**43.1**) | 55.3 (+28 %) | 64.7 (+50 %) | **41.8 (−3.2 %)**; −7.8 … +2.9 % over the 3 runs |
| OLMo-1B q4mix | 45.8, 53.9, 56.9 (53.9) | 51.6 (−4 %) | 55.1 (+2 %) | 55.1 (+2 %; no experts) |
| Qwen2.5-0.5B | 21.3, 21.6, 24.5 (21.6) | 21.3 (−1 %) | 25.3 (**+17 %**) | 25.3 (+17 %; no experts) |

**Acceptance S2 (OLMoE error ≤ 15 % without fitting): PASS (−3.2 %).** All three programs stayed bit-identical
to the engine (`correct_vs_engine`).

**Not hidden.** With the curve measured on this host, Qwen is **+17 %**; it was +4 % with the phase-17 curve on the old
host. Qwen's matrices (896-wide) are smaller than every measured size point, so they come from the extrapolated end
segment. The 2048×2048 Q4 point (215 µs, between 116 µs at 1× and 339 µs at 4×) looks high, and each point is a single
1.5 s measurement. Next step: repeat every size point 3× and add 896-wide shapes. Qwen and OLMo are not part of the
S2 gate. The one-thread (n = 1) contention rows are noisy (one 1-thread OpenMP team lets the inner kernel fork); the
model never uses n = 1.

## Tests
`tests/test_void_sim.py` adds `TestExpertParallel`:
* 8 equal experts on 4 workers take 2 rounds, 4 experts take 1, and the serial model is slower.
* T > `par_t` reproduces the serial model exactly.
* The recorded OLMoE error is within 15 %.

Run: 10/10 OK.
