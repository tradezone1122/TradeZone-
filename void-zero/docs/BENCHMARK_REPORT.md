# VOID ZERO — Benchmark Report (consolidated, after Phase 17)

Machine: KVM VM, 4 vCPU Xeon @ 2.1 GHz (AVX-512 VNNI, AMX-INT8), 15 GB RAM, virtual disk. **No GPU, no FPGA, no
VOID hardware.** Labels: MEASURED (this CPU) · SIMULATED (cycle model) · HDL SIMULATION (RTL in Icarus Verilog).
Protocol for new numbers: 1 warm-up + ≥ 5 runs, medians, `vz_repro.compare` (distinct only if run ranges do not overlap),
manifests in the result files. Older results (before docs/PHASE14) have no manifest and are kept as historical.

## 1. Model execution on this CPU (MEASURED)
| Model / file | Engine | prefill tok/s | decode tok/s | ppl | Source |
|---|---|---|---|---|---|
| OLMoE-1B-7B Q4G64 (4.0 GB) | vz_llm, RAM | 57.8 (64-token prompt) | 24.3 | 19.83 (ppl1024) | results/phase17/awq_eval.json |
| OLMoE-1B-7B **Q4G64-AW** (4.0 GB) | vz_llm, RAM | 64–67 | 26–27 | **18.31** | same + awq_speed_interleaved.json |
| OLMoE-1B-7B Q8G64 (7.4 GB) | vz_llm, RAM | 56.4 | 17.9 | 18.05 | same |
| OLMoE-1B-7B q4_0 GGUF | llama.cpp (llama-cpp-python 0.3.38) | 82.2 | 23.4 | 19.14 | same |
| OLMoE Q4, AMX opt-in | vz_llm / VOID runtime | 58.9 / 81.3 | 25.0 / 26.4 | ±0.2% | docs/PHASE16 |
| Qwen2.5-0.5B Q4, AMX opt-in | vz_llm / VOID runtime | 478 / 481 | 47.0 / 45.4 | −0.44% | docs/PHASE16 |
| OLMoE Q4 streaming, 12 expert slots, prefetch | VOID runtime | — | 5.94 → 7.60 (+28%, distinct) | identical | docs/PHASE10E |
| OLMoE Q4 under 512 MB…6 GB limits | vz_llm stream + planner | — | 1.5–2.3× vs phase-7 policy | identical | docs/07 |
VOID LANG programs reproduce the engine bit for bit (OLMoE, OLMo, Qwen); their speed equals the engine's within noise
(docs/PHASE14 corrected the earlier "+20–35% prefill" claim).

## 2. Quantisation (MEASURED) — docs/QUANTIZATION_REPORT.md
Held-out ppl gap to Q8: Q4G64 +5.1…+10.6% → **Q4G64-AW +1.3…+3.6%**; llama.cpp q4_0 +6.2…+8.5%. KL to Q8: 0.221 →
0.032 (GGUF 0.198). Same file size and speed as Q4G64.

## 3. Security (MEASURED) — docs/SECURITY_AUDIT.md
Fuzzing: 14 crashes in 600 mutated files before; 0 in 1200 after; 0 ASan/UBSan reports.

## 4. RTL (HDL SIMULATION) — docs/HARDWARE_DESIGN.md
Tile: 4096/4096 bit-exact on OLMoE `blk.3.wq` and `blk.3.wo`, 1027 cycles (ideal 1024). 4-tile cluster through the
NoC: bit-exact on expert 12 `w_up`/`w_down`; host-port DMA dominates (25× the ideal compute time). Synthesis estimate
per tile: ~32 k LUT, 2.2 k FF, 120 BRAM36, 1 DSP (Yosys, no timing).

## 5. Simulator accuracy (SIMULATED vs MEASURED) — phase 17
The `cpu4_*` presets model this CPU; the check is decode ms/token of the same VOID LANG runs (16 steps). The CPU
measurement itself varies between runs, so all runs are listed.

| Model | MEASURED CPU decode ms/token (phase 11; phase 17 ×3) | `cpu4_calibration` (constant efficiency 0.3) | `cpu4_kernel_curve` v1 (Q4 size curve only) | **`cpu4_kernel_curve` v2** (per-dtype size curves) |
|---|---|---|---|---|
| OLMoE-1B-7B | 44.9; 44.8, 44.0, 41.8 | 52.1 (+18% vs median 44.0) | 55.3 (+26%) | 55.3 (**+26%**) |
| OLMo-1B q4mix | 47.2; 59.9, 55.3, 47.6 | 71.7 (+30%; +20…+52% over the range) | 38.1 (−31%) | 51.6 (**−7%**; −14…+9%) |
| Qwen2.5-0.5B | 20.2; 22.0, 20.5, 19.8 | 20.3 (−1%) | 22.1 (+8%) | 21.3 (**+4%**) |
Raw: `results/phase17/sim/sim_programs_curve_v1.json`, `sim_programs_curve_v2_run{1,2}.json`; kernel data
`results/phase8_1/step5/kernel_bench.jsonl`, `results/phase17/sim/kernel_bench_sizes.jsonl`.

How the curve was obtained (no tuning to model results): v1 used the phase-8.1 kernel microbenchmarks (Q4 sizes, T and
dtype ratios at one shape). Checked against the models it **failed** on OLMo (−31%). The reason was found in the data,
not by fitting: OLMo-q4mix has large **Q8** matrices (MLP 8192×2048, head 50304×2048) whose cost v1 extrapolated from a
small Q4 shape. New microbenchmarks of Q8/F32/Q4 at those sizes (`kernel_bench_sizes.jsonl`) gave v2; no parameter was
adjusted to model-level times. **Remaining error: OLMoE +26%** — the engine runs selected experts in parallel (one
thread per expert, `VZ_EXPERT_PAR`), while the simulator places all experts of the CPU preset in one group and runs them
one after another on all 4 "tiles". Modelling that needs single-thread-under-contention kernel data (next step);
`cpu4_calibration` is kept unchanged for comparability with phase 11.

## 6. Not measured (BLOCKED)
NVIDIA GPU (no GPU; harness refuses, docs/PHASE13), FPGA (no board), VOID hardware (none), physical external SSD 5 TB
(no device), energy (no power measurement on this VM).
