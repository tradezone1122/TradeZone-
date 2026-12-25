# VOID ZERO — requirements and decisions log (binding across sessions)

Every directive from the project owner and every engineering decision is recorded here, newest first, so that no
requirement is lost between conversations. Read this file before any change. Progress: `VOID_ZERO_MASTER_PROGRESS.md`;
per-change history: `docs/CHANGELOG_PRE_HARDWARE.md`.

## Standing rules (all directives so far; still binding)

* Continue in this repository and branch (`claude/void-zero-memory-computing-qcfhzy`). No new project, no rewrite.
  Inspect the latest commit, reports, files and tests before any change.
* Never delete code, tests, data, results, logs or models. Never hide a failing test. No mocks presented as results.
* VZM / VZX / VZX-H formats unchanged unless a documented need exists and compatibility tests pass.
* No NVIDIA GPU / CUDA / NVSHMEM in the VOID execution path. No purchases.
* No GUI and no installer for now.
* No nominal engines: every new engine must be connected to real execution, tested, and its effect measured — alone
  and inside the whole system. Expert prediction or speculative prefetch is NOT adopted if it raises time or bytes
  without a net gain.
* Every number labelled: CPU / ARCH / HDL-SIM / FORMAL / SYNTH-EST / FPGA / ASIC / PUB. Simulation is never presented
  as hardware; simulation results are never compared with real GPU results as if fair.
* No tokens/s, frequency, power, GPU-parity or 3X claim without a real measurement on real hardware with the fixed
  protocol (same model, settings, prompts). 3X is an ambition, not a result.
* External code: only projects actually delivered; check every file exists before claiming analysis; review the licence
  before using anything; no code copied whose licence forbids it; document what was re-implemented. Downloaded files
  are untrusted (own directory, `python3 -I`, never executed); the checkpoint's remote tokenizer code is never run.
* Kimi K3.1 Pro is the primary test: original weights and their integrity, model quality, MoE routing, KDA / MLA /
  DSA, KV cache and state preserved; results compared with an independent reference.
* Target machine: 24 GB RAM + 5 TB external SSD, no NVIDIA GPU. Weights stay on the SSD and are streamed to RAM and
  engines; the SSD is never assumed to be as fast as RAM / HBM.
* Every improvement is tested on the same model, inputs and measurement settings, before / after.
* After every phase: report modified files, new files, tests run (pass / fail), numbers, real performance change,
  remaining problems, next task, exact resume point; update `VOID_ZERO_MASTER_PROGRESS.md`; send the reports.
* Reply in English; short acknowledgement after each operation; do not wait for approval between safe steps.
* Reports are delivered as AT MOST TWO files: docs/VOID_ZERO_REPORT.pdf (status and results, incl. master progress)
  and docs/VOID_ZERO_REVIEW.pdf (technical review) — owner request 2026-12-05.

## Directive 2026-12-05 (e) — VOID MASSIVE PARALLEL COMPUTING (Chief Hardware Architect)

Many execution units in parallel instead of one faster unit: study 16 / 64 / 256 / 512 / 1600 units (physical units,
logical units, virtual workers, hardware engines; many logical workers over fewer physical units). Research target,
NOT a claim that 1600 units give 1600x. Phases: (1) inspect the real state (branch, commit, reports, S19 / S19b,
CORE, QMV / MAC, VPU / SIMD, ATTENTION, MoE, KDA, DMA, MEMORY, NoC, runtime / scheduler, multi-engine, tests, RTL,
formal; what exists vs simulation vs theory); (2) design VOID MASSIVE PARALLEL COMPUTING ENGINE; (3) distribute Kimi
K3.1 Pro operations (MoE experts, routing, attention, KDA, MLA, DSA indexing, dense, normalisation, memory transfers,
KV cache) with a dependency-aware scheduler (placement, start time, parallel vs dependent, idle, no repeated transfers,
uneven sizes); (4) VOID PARALLEL INTERCONNECT (mesh / NoC, local and shared memory, routing, synchronisation, load
balance, communication scheduling, deadlock prevention, fault isolation; compare designs by measurement /
simulation; communication must not exceed compute); (5) memory and storage on 24 GB RAM + 5 TB external SSD (weights
on the SSD, loaded on demand; never assume memory for 1600 units): bandwidth, capacity, data movement, cache,
interconnect bandwidth, storage bottlenecks; (6) repeatable experiments at 16 / 64 / 256 / 512 / 1600 logical units vs
the current state: execution time, throughput, latency, parallel efficiency, communication overhead, memory bandwidth,
idle time, load imbalance, CPU, RAM, data volume; where scaling turns over; Amdahl, not everything is parallel;
(7) integrate with the real Kimi engine (MoE / experts first, then attention / KDA, several engines), keep op order and
dependencies, compare numerically with the reference, reject unacceptable quality loss — Kimi THROUGH the parallel
architecture, not a separate synthetic benchmark; (8) RTL + SystemVerilog tests + formal where possible (concurrency,
errors, memory conflicts); keep software sim / RTL sim / formal / FPGA / ASIC separate. Files:
VOID_MASSIVE_PARALLEL_ARCHITECTURE.md, VOID_PARALLEL_BENCHMARKS.md, VOID_ZERO_MASTER_PROGRESS.md. Final report answers
10 questions (existed before, added, files, tests, results per level, real speed-up, comm / memory / sync share, real
Kimi or simulation, what needs RTL / FPGA / ASIC, next step).

## Directive 2026-12-05 (d) — VOID MULTIPLICATIVE ACCELERATION ENGINE (strategy)

A set of architectural, software and hardware improvements that work TOGETHER for a large cumulative speed-up of
Kimi K3.1 Pro. Start from ONE unified, re-measurable baseline; never combine numbers from different tests.
1. Measure the current gap between VOID ZERO and a GPU reference with the same model, settings, prompts and suitable
   hardware conditions.
2. Split execution time into: memory transfer, weight loading, expert execution, dense matrix ops, attention, KDA,
   MoE routing, quantisation, scheduling, synchronisation.
3. Identify the independent speed-up opportunity of each part.
4. Integrate: memory acceleration, parallel execution, compute-in-memory, neural shortcut, model companion, adaptive
   precision, expert intelligence, multi-token verification.
5. Measure each improvement alone, then all combined.
6. Compute the REAL cumulative speed-up without counting the same improvement twice.
7. Use Amdahl's law for the limits set by the parts that cannot be improved.
8. Table: baseline latency, optimised latency, individual speed-up, combined speed-up, accuracy change, memory use,
   data movement, GPU performance gap.
Ambition: 1600× over the OLD baseline, then beyond — NOT considered possible or achieved before it is proven.
Continue the current VOID ZERO; no separate project; add the strategy to VOID_ZERO_MASTER_PROGRESS.md.

## Directive 2026-12-05 (c) — a new execution architecture to compete with a strong GPU

Not only SSD / cache: a radical change in how the model executes. Study AND prototype, for each direction: the
architectural idea, applicability to Kimi K3.1 Pro, software and RTL changes, a prototype inside the project,
correctness tests, measured reduction of compute and data movement, execution time before / after:
1. VOID NEURAL SHORTCUT ENGINE — reuse intermediate results, remove repeated computation, model stays correct.
2. VOID PARALLEL THINKING ENGINE — reorganise Attention / MoE / KDA / other ops to cut sequential execution.
3. VOID MODEL COMPANION — small helper model predicting several tokens; speculative decoding verified by Kimi.
4. VOID COMPUTE-IN-MEMORY — move compute next to / inside memory; cut weight and data transfer.
5. VOID DYNAMIC EXECUTION ENGINE — find what can run in parallel vs what depends on earlier results; schedule it.
Also search for other unconventional innovations with a larger jump. Never skip layers or necessary computation in a
way that changes Kimi's behaviour without measuring output quality. Simulation is not hardware performance. No GPU-speed
claim before a fair benchmark. Add this direction to VOID_ZERO_MASTER_PROGRESS.md.

## Directive 2026-12-05 (b) — deep R&D on Kimi slowness (weights transfer, memory, execution)

No cosmetic gains: look for architectural solutions giving a large jump. (1) Diagnose every layer of execution with
fresh measurements where possible: SSD I/O, RAM bandwidth, weight loading, dense BF16 processing, MXFP4 expert loading,
MoE routing, expert cache, CPU compute, quantisation, decompression, DMA, interconnect, scheduling — cost in time,
bytes and memory. (2) VOID MEMORY ACCELERATION ARCHITECTURE: A weight residency engine, B expert cache engine
(layer-pinned, cost-aware admission), C parallel streaming engine (overlap without destructive read interference),
D weight compression engine (decompression speed vs transfer saved), E adaptive precision engine (per weight group by
quality impact), F memory scheduler (SSD → RAM → engines, proactive). (3) TOP PRIORITY: fewer bytes per token without
harming quality — test Q8 + outlier split, Q4 where sensitivity allows, residency, expert cache, data reuse, read
ordering, fewer copies; nothing adopted before Kimi output quality is tested. (4) VOID DRAFT ENGINE: small RAM model
proposing several tokens, speculative decoding with multi-token verify and KDA state rollback; measure acceptance,
tokens per verify, draft cost, verify cost, net speedup — success only if total generation time drops. (5) New
designs connected to the architecture and testable (less weight transfer, less re-reading, parallelism, engine-local
memory, less expert waiting, fewer unnecessary ops). (6) Target 24 GB RAM + 5 TB external SSD, no NVIDIA GPU; measure
real limits; never assume SSD ≈ HBM. (7) Start by measuring the bottlenecks, then implement the three highest-impact
improvements: code, tests, before / after, quality check, bytes saved, real time-per-token change.

## Directive 2026-12-05 (chief architect / development lead)

Priority of goals: (1) performance competitive with strong GPUs on Kimi K3.1 Pro in a fair test, keeping quality;
(2) then exceed it; (3) auxiliary AI engines that speed up large models; (4) complete VOID ZERO (software,
architecture, RTL/HDL, formal, FPGA, ASIC).

Urgent order of work (starting from S19 / S19b):
1. S15 unified benchmark harness.
2. Cost-aware admission connected to real Kimi execution.
3. RAM-resident draft model.
4. Multi-token verification with KDA state rollback.
5. Prefill T > 1 optimisation.
6. Per-tensor Q4 / Q8 sensitivity validation.
7. EP dispatch connected to the multi-engine.
8. Streaming expert parallelism completed.
9. Layer-pinned expert cache on longer context and generation.
10. Test on a real machine with RAM + external SSD.

Auxiliary engines (directions, not claims): DRAFT, EXPERT INTELLIGENCE, MEMORY INTELLIGENCE, ADAPTIVE PRECISION,
MULTI-TOKEN, PREFETCH, EXECUTION SCHEDULER, STREAMING. Architecture components whose connection must be proven
(not just files): CORE, ISA, COMPILER, RUNTIME, VPU, QMV, ATTENTION, MoE, KDA, MEMORY, DMA, NoC, MULTI-ENGINE,
COMPRESSION, QUANTIZATION, SCHEDULER, RELIABILITY. RTL / FPGA / ASIC: Kimi whole-model HDL sim, Kimi multi-engine
RTL, DSA indexer > 2048, ECC / parity, formal, synthesis readiness, FPGA integration, ASIC readiness.

Benchmark metrics required: prefill tokens/s, decode tokens/s, TPOT, TTFT, peak RAM, peak VRAM (GPU reference),
SSD read bandwidth, total bytes read, CPU utilisation, energy when measurable, model accuracy, output quality,
end-to-end time; before / after every improvement.

## Directive 2026-12-05 (f) — independent, scalable VOID architecture (distributed memory, predictive execution, adaptive compute, runtime)

Cumulative on this branch (no new project, no rewrite). Rules restated by the owner: audit the whole repository first;
search before assuming an engine is missing; never duplicate an engine whose function exists (improve it instead);
never delete or replace files, tests, models or data; keep VZM / VZX / VZX-H; change the core design only when tests
and measurements show it is needed; implement the safe improvements, not only a plan; no faster-than-NVIDIA claim
without one unified real test; label every result CPU MEASURED / ARCH SIMULATION / HDL-SIM / FORMAL / FPGA / ASIC.

Work items: (2) VOID Distributed Memory — place weights across units, local memory per unit, less movement, no
duplicate loads, a location map, limited memory, external storage on demand, RESUME AFTER INTERRUPTION, measure
transfer / wait / memory (SSD is never treated as HBM / local memory). (3) VOID Predictive Execution — predict MoE
experts, prefetch, predict attention data, cut expert wait, cancel unneeded loads, measure prediction accuracy and
unused bytes, compare with the previous system; outputs and their order must not change. (4) VOID Adaptive Compute —
pick execution units per op, load-based distribution, per-layer precision only after a BF16 / reference check,
rebalance a congested unit, parallel and sequential ops, measure every decision. (5) Scaling — hierarchical
interconnect, communication / synchronisation overhead, load imbalance, expert placement, unit counts, mesh / ring /
crossbar / hierarchical, RTL→FPGA path; 1600 logical workers are NOT 1600 physical processors. (6) VOID Runtime manages
units, tasks, memory, weight loading, data movement, MoE and attention, resources, resume, performance / error
monitoring — engines connected in the execution path. (7) Models: Kimi K3.1 Pro, MoE, dense, reasoning, vision,
audio, multimodal — test what exists in the repository first; claim nothing untested. (8) Before / after for every
improvement: prefill, TPOT, tokens/s, memory, storage read bandwidth, communication, synchronisation, power when
measured, output quality vs the reference; effect of unit count, memory size, storage speed; never compare a
simulation to a real GPU as equivalent. (9) RTL readiness, missing units, HDL-SIM, formal, FPGA / ASIC requirements
(memory, links, power); no claim of hardware before it is built and tested. (10) MASTER_PROGRESS, engines (new and
pre-existing), files, real results, failures with causes, tasks blocked on unavailable hardware, exact resume point.

## Decisions

| Date | Decision | Evidence |
|---|---|---|
| 2026-12-05 | Expert-history predictors (22–32 % recall) not adopted | `results/kimi_k31/trace_predict.json` |
| 2026-12-05 | Prefetch admission must be bounded by the compute window (FIFO over-issue is worse than none) | `results/kimi_k31/prefetch_admission.json` |
| 2026-12-05 | Self-draft re-streams dense weights → not for the 24 GB laptop; RAM-resident drafter first | `results/kimi_k31/selfdraft_bytes_model.json` |
| 2026-12-05 | Streaming EP kept for engine-resident weights only | `results/kimi_k31/ep_stream_sim.json` |
| 2026-12-05 | Self-draft d2 real-weight run deprioritised behind the S15 harness (network bandwidth shared) | this log |
| 2026-12-05 | Old baseline for the multiplicative ledger = whole-model decode token of `gen_paris.json` (CPU, BF16, weights over the network, 897.8 s mean of steps 1-2); GPU row PUB only until a GPU run of the same harness exists | `results/kimi_k31/gen_paris.json`, `docs/VOID_ZERO_GPU_COMPARISON.md` |
| 2026-12-05 | Directive (f): improve existing engines (S25 prefetch, ParallelExperts, KimiPacked fmt_map, residency planner, dyn exec) rather than add parallel copies; new code only for missing functions (execution checkpoint / resume, runtime composition, dynamic rebalancing) | audit, docs/VOID_ZERO_RUNTIME_ARCHITECTURE.md |
| 2026-12-24 | Owner's product vision (recorded as GOAL, not as a result): run complete AI projects locally with no cloud and no GPU; also host large application platforms (e-commerce class, "like Shopify"); later a dedicated VOID processor with its own software stack, intended to exceed GPUs; the "1600 units" are meant to be AI agents/workers running on it. Status today: local CPU execution of real models MEASURED (Qwen2.5-0.5B 46 tok/s, OLMo-1B 21 tok/s, CPU); faster-than-GPU NOT measured (no fair benchmark exists); VOID processor = RTL + HDL simulation + formal only; 1600 units = logical software workers; application hosting not started | `results/platform/real_models.json`, this log |
| 2026-12-24 | Directive "VOID ZERO — Physical Processor / Compute Module Design": design the physical part (socketed, CPU-sized, not a GPU card), CPU + VOID engines + intelligence controller + interconnect + memory controller + support blocks; package, motherboard, RTL with tests, fabrication comparison, BOM, phased cost (no software-developer cost), roadmap, verification plan; 13 docs in `hardware/void_zero_processor/`; audit before changing anything; no purchase / fabrication without approval. Done: SoC v0 (new control CPU + existing engines) in HDL simulation with firmware; package = compute module 52.5 × 52.5 mm in an LGA socket (PROPOSAL) | `hardware/void_zero_processor/` |
| 2026-12-24 | QMV memory-area study (owner directive): split QMV area, inventory all flip-flops / memories, SRAM-macro QMV keeping behaviour and formats, FF vs SRAM vs hybrid on an identified 130 nm library (IHP SG13G2), equivalence tests, VZP-1 10 mm² budget, remove / reduce / defer list, VZP-1 kept separate from VZP-2; no engine count increase; no SRAM claim before synthesis. Done: `MEM` option in vz_tile / vz_qmv_unit (default unchanged), cycle-identical HDL-SIM, SYNTH-EST −83 %, VZP-1 does not fit 10 mm² at 60 % utilisation (needs ~70 % or ~10.7–11 mm²) | `hardware/void_zero_processor/QMV_MEMORY_AREA_STUDY.md` |
| 2026-12-24 | Directive "VZP-1 COMPLETE RTL IMPLEMENTATION & SILICON READINESS": IHP SG13G2 ~10–11 mm², one reduced engine, existing CPU, 4 KiB RAM, boot ROM, SRAM macros, FPGA companion, JTAG, no VZP-2 features; tasks A–F + SoC + E2E + verification + OpenROAD physical design + FPGA prep + 6 reports with status words; no purchase / fabrication order. Done: all RTL, firmware, chip E2E bit-exact (HDL-SIM), formal (FIFO, TAP, engine 4 options, QMV DIVW 0/4), synthesis 3.19 mm² cells + 1.37 mm² macros (SYNTH-EST), placement + CTS 69 % of a 2.8 mm core (P&R-EST), STA typ WNS −2.13 ns @ 30 ns after CTS (not timing-verified), global routing overflows in 3 runs (2.8 mm and 3.4 mm cores; remaining overflow inside the macro block ⇒ next: periphery macro floorplan; die may exceed target, ≈14–16 mm² ARCH, if lower utilisation is needed), FPGA prototype simulated only. VPU banks kept as flip-flops (same-cycle read + write) | `hardware/void_zero_processor/VZP1_IMPLEMENTATION_STATUS.md` |
