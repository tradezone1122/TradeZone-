# VOID ZERO — independent, scalable architecture: distributed memory, predictive execution, adaptive compute, runtime (directive 2026-12-05 f)

Branch `claude/void-zero-memory-computing-qcfhzy`. Cumulative on the existing project (no new project, no rewrite, nothing
deleted; VZM / VZX / VZX-H unchanged). Labels: **CPU** (measured in this 4-core / 16 GB container, Kimi weights over
the network), **ARCH** (simulation / model), **HDL-SIM** (Verilator), **FORMAL** (Yosys k-induction), **SYNTH-EST**
(Yosys, no place & route). No FPGA, ASIC or GPU result exists in this phase; none is claimed.

## 1. Audit first: what already existed (improved, not duplicated)

| Function asked for | Existing engine (before this phase) | What this phase did |
|---|---|---|
| Weights in limited RAM, external storage on demand | KimiHub streamed reader, PackStore (SSD), residency planner `plan_residency` (S18), budget engine (`vz_budget_engine.py`), adaptive residency (`vz_adaptive.py`) | kept; new N-unit placement map on top (§2) |
| Expert prediction + prefetch + cancellation | S25 `issue_prefetch` (own router on the attention input, admission bounded by the compute window, cancel at routing) | added the accuracy / wasted-bytes summary used by the runtime (§3) |
| Attention data ahead of use | dense next-layer prefetch on `hub.bg` (S19); KV / DSA caches are RAM-resident | unchanged (documented) |
| Execution units per op, parallel and sequential ops | ParallelExperts (S32), dynamic-execution graph (`vz_dyn_exec.py`) | dynamic logical→physical rebalancing (§4) |
| Per-layer precision with a quality gate | `KimiPacked(fmt_map=…)`, precision check (S27) | strict gate enforced by the runtime; nothing adopted by default (§4) |
| Units / interconnect study | `vz_parallel_sim.py` (S31) | crossbar, cluster size, dataflow sync, barrier tree, exact KDA split (§5) |
| Runtime | `src/vz_rt.c` (VZX programs: OLMoE / OLMo / Qwen on CPU / NDP / FPGA backends); Kimi runs through `KimiReal` | new Kimi runtime composing the existing engines, with resume and monitoring (§6) |
| Resume after interruption | **did not exist** | execution checkpoint (§2b) |

## 2. VOID Distributed Memory (`tools/vz_dist_mem.py`, ARCH)

A placement map for the **exact** Kimi K3.1 Pro tensors (497,340 language-model tensors from the pinned checkpoint
headers, 1,560 GB as stored): every matrix is split into the same 16-row shards the executor uses, each shard owned by
exactly one unit (no duplicated matrix bytes; only vectors / norms are replicated and reported). Tiers in order: unit
memory → host RAM (14 GiB) → SSD, hottest first (dense / attention / shared / router = every token; a routed expert's
heat = its selection frequency on real routes). `where(name)` returns the owner units and row ranges;
`token_movement()` gives the bytes one decode token reads from each tier and the data-movement time (bandwidths are
PARAMETERS; unit 100 GB/s, host link 50 GB/s, SSD 7 or 2 GB/s — the SSD is never treated as RAM / HBM).
Results `results/kimi_k31/dist_mem.json` (heat from every position EXCEPT the measured decode token — out-of-sample):

| Units × unit memory | On units | Host RAM | SSD | Data-movement time per decode token (SSD 7 / 2 GB/s) |
|---|---|---|---|---|
| 0 (laptop: RAM + SSD only) | — | 15.0 GB | 1,545 GB | 17.8 s / 62.3 s |
| 16 × 16 GB | 256 GB | 15.0 GB | 1,290 GB | 1.30 s / 4.56 s |
| 64 × 16 GB | 981 GB | 15.0 GB | 564 GB | 0.58 s / 2.03 s |
| 256 × 8 GB | 1,560 GB (all) | 0 | 0 | 5.9 ms |
| 512 × 4 GB | 1,560 GB (all) | 0 | 0 | 3.2 ms |
| 1600 × 1 GB | 1,182 GB | 15.0 GB | 363 GB | 0.31 s / 1.07 s |

Reading: any configuration that leaves experts on the SSD is bound by the SSD (a token needs ~16 cold experts per layer
that the heat did not predict); only a machine holding the whole model in unit memory reaches milliseconds (and then
compute + interconnect decide, §5). With in-sample heat the spill rows looked ~100× better — that optimistic version is
NOT used. Data-movement time only; compute and interconnect are in `parallel_sim.json`.

## 2b. Resume after interruption (CPU, tested)

`KimiReal.save_state / load_state`: position, KDA conv tail + recurrent state of every KDA layer, MLA latent / rope-key /
DSA index-key cache rows `[0, pos)` of every MLA layer. One commit point: the state file `<prefix>.<pos>.npz` is written
and fsynced, then the pointer `<prefix>.json` (file, SHA-256, pos, meta) is replaced atomically; a crash before the
replace leaves the previous checkpoint valid. Load verifies the SHA-256, layer set, shapes and `max_seq`.
`tools/vz_kimi_generate.py --checkpoint P [--resume]` saves after every generated token and continues from the last
committed one. `tests/test_resume.py`: interrupted + resumed == uninterrupted **bit for bit** (real VOID kernels,
synthetic KDA + MLA cache); corrupt file, wrong layer set, too-small `max_seq` refused; a crash injected exactly at the
commit leaves the previous checkpoint loadable.

## 3. VOID Predictive Execution (existing S25 engine, measured)

Prediction = the layer's own router on its attention input, ranked; admission bounded by the measured compute window;
unused prefetches not yet started are cancelled at routing time; outputs bit-identical (routing is recomputed, the
prefetch only moves bytes earlier). Earlier measurement (S26 I/O A/B, CPU, 4 layers): admission added no gain beyond
noise (TPOT 38.46 → 38.33 s, bytes +0.15 %) because the compute window on this CPU is short relative to the network.
The runtime now reports, per phase, issued / hits / cancelled / wasted prefetches, **precision** (hits / issued),
**recall** (hits / experts used) and **wasted bytes** (`pf_summary`). Real-weight numbers: §7 (runtime check).

## 4. VOID Adaptive Compute

* **Dynamic rebalancing (CPU, tested):** `ParallelExperts(sched="dynamic")` keeps weight-stationary ownership (logical
  worker j owns shard j) but physical workers pull logical workers from one queue, largest work first. Bit-identical
  for 4 … 1600 logical workers (`tests/test_parallel.py`); with one physical worker congested (+4 ms per task, test
  injection) the dynamic mapping finishes in < 0.8 × the static round-robin time (asserted). Interconnect bytes are
  computed from the actual assignment.
* **Precision per layer role (CPU-measured gate, enforced):** `PrecisionPolicy` reads `precision_check.json` (BF16
  reference, real weights) and refuses Q4 for any role that failed the strict gate (prefill error ≤ 3 × Q8 and route
  agreement ≥ Q8 − 0.01). Pass: kda.qkv, attn.gate, attn.o, moe.latent; fail: moe.shared_expert. **Nothing is adopted
  by default** — the whole-model token check is still pending.
* **Hardware counterpart — `rtl/vz_task_pull.sv` (HDL-SIM, FORMAL, SYNTH-EST):** idle units pull the next task from
  one queue (round-robin among requesters, one grant per cycle). HDL-SIM with tasks = the 102 routed experts of real
  Kimi layer 1 over every reference position (duration = tokens × 64 cycles, ARCH cycle model), 4 units
  (`results/kimi_k31/task_pull_hdl.json`):

  | Case | Pull dispatcher | Static round-robin | Lower bound |
  |---|---|---|---|
  | equal units | 2,078 cycles | 2,240 | 2,048 |
  | unit 0 four times slower | 2,594 | 8,960 | 2,521 |
  | unit 2 four times slower | 2,593 | 7,680 | 2,521 |

  Handshake cost ≈ 2 cycles per task: with tiny tasks (4 cycles) the pull dispatcher was SLOWER than static (24 vs 16
  cycles) — recorded, it matters only for tasks of a few cycles. FORMAL (k-induction, unbounded): one-hot grants,
  grants only to idle requesters and only when a task exists, no queue over/underflow, conservation (issued + queued
  = loaded, i.e. every task issued exactly once); a mutated design (grant on an empty queue) fails the proof.
  SYNTH-EST (UltraScale+ cells): 4 units ≈ 52 LUT / 38 FF; 16 ≈ 272 LUT / 52 FF; 64 ≈ 1,780 LUT / 102 FF
  (`results/kimi_k31/task_pull_synth_xcup.txt`) — for 1600 units: one puller per 16-unit cluster + one cluster-level
  puller.

## 5. Scaling and interconnect (ARCH, `results/kimi_k31/parallel_sim.json` → `interconnect`)

Exact Kimi decode shapes, real routes, granule auto; local 50 GB/s, 512 GFLOP/s per unit, 16 GB/s links, 4 ns per hop
(ASSUMED). New options (defaults unchanged, earlier rows reproducible): crossbar topology; hierarchical cluster size;
`sync=dataflow` (a barrier only after stages that gather data); `barrier=tree` (dedicated log2 N AND-reduce tree);
`split_heads=kda` (KDA recurrent state split by value rows — exact: each row of S updates independently) or `all`
(+ MLA KV chunks merged by softmax-merge, modelled pessimistically as an all-gather).

| 1600 units | Latency | Efficiency | Comm | Sync | Idle |
|---|---|---|---|---|---|
| mesh, global barrier (S31) | 2.250 ms | 0.33 | 22 % | 24 % | 21 % |
| mesh, dataflow + tree | 1.776 ms | 0.42 | 28 % | 3 % | 27 % |
| ring, global → dataflow + tree | 9.50 → 4.07 ms | 0.08 → 0.18 | | 58 → 2 % | |
| crossbar (2.56 M crosspoints — not buildable) | 2.34 ms | 0.32 | 47 % | 0 % | 21 % |
| hier c=16, global (S31 chosen) | 1.483 ms | 0.50 | 8 % | 9 % | 33 % |
| hier c=16, dataflow + tree | 1.407 ms | 0.52 | 9 % | 4 % | 34 % |
| **hier c=16, dataflow + tree + exact KDA split** | **1.237 ms** | **0.60** | 10 % | 5 % | 25 % |
| hier c=64, dataflow + tree | 1.379 ms | 0.53 | 7 % | 4 % | 35 % |

At 512 units the same changes give 2.832 → 2.653 ms (efficiency 0.81 → 0.87); at 256 units 5.13 → 5.00 ms. Remaining
1600-unit overhead: idle 25 % (stages with fewer rows than units: MLA heads, routing, small projections) and comm
10 %. Crossbar loses at 1600 (single port per unit, ingress-bound) and is unbuildable; ring needs the barrier tree.
**1600 logical workers ≠ 1600 processors:** the virtual rows (1600 logical on 16 / 64 / 256 physical) cost 22–29 %
over the physical-only machine; on the 4-core CPU the logical workers are threads (§7).

## 6. VOID Runtime (`tools/vz_kimi_runtime.py`)

One object that runs Kimi with the existing engines connected in the execution path: hub (coalesced / demand-first I/O
or byte-capped memo) → KimiPacked (Q8 / Q4, PackStore, residency budget, precision map from the policy) → S25
prediction / prefetch → ParallelExperts (static or dynamic) → checkpoint after every phase. Monitoring per phase: wall,
CPU utilisation, bytes read and read bandwidth, expert / dense wait, expert compute, prefetch precision / recall /
wasted bytes, logical-worker communication MB and idle share, peak RSS, output SHA-256, errors, resumes. Fault
handling: an exception in a step is recorded, the last committed checkpoint is restored and the step retried once
(`tests/test_runtime.py`: a fault injected in the middle of decoding, with the state corrupted by the half-done step,
gives exactly the uninterrupted outputs).

## 7. Real-weight measurements of this phase (CPU)

<!-- F_REAL -->Pending in the measurement chain: parallel experts static vs dynamic on real weights
(`parallel_check.json`), runtime base vs all engines (`runtime_check.json`), BF16 verify diagnosis.

## 8. Multi-token verify discrepancy — diagnosis (CPU, real weights)

`verify_cost.json` (T = 1…4, 4 layers): compute 19.3 / 26.6 / 31.4 / 35.5 s per pass (4 tokens cost 1.84 × one token);
but the T ≥ 2 hidden state differs from sequential decoding by 0.135 (relative). `verify_diag.json` (q8 path) dumps
every layer for (a) one token per forward and (b) both tokens in one forward: token 0 agrees everywhere (≤ 6e-7);
token 1 agrees through layer 1's FFN input (2e-7) but layer 1's MoE output differs by **1.9e-3** with identical routes;
the difference grows (layer 2: 6e-3) and flips two experts in layer 3 (256 ↔ 477) → 0.135. Ruled out with direct
tests: MXFP4 expert kernel (batched = per-row exactly), Q8 pack incl. outlier split (≤ 7e-8), BF16 matmul (≤ 7e-7),
sigmoid router (exact), situ (element-wise), the `ffn` code path on a synthetic MoE layer (2e-7 per row). The cause is
therefore specific to the real-weight packed path and is **not yet found**; the BF16 run of the same diagnosis decides
whether it is in the pack path. <!-- F_DIAG -->**BF16 result (verify_diag_bf16.json):** the same 2-token-vs-sequential comparison with every matrix in BF16 (no Q8 pack) stays exact to float32 rounding: layer 1 token 1 ffn_out 8.0e-7, layer 3 token 1 ffn_out 1.1e-6, routes equal at every layer measured. So the discrepancy is **inside the KimiPacked Q8 pack path on real weights** (BF16 path clean). Next isolation step queued: the same packed instance and layer-1 weights, `ffn` on both rows at once vs one row at a time (separates a batch dependence inside the pack path from a calibration / state difference between the two runs). Until then multi-token verification is NOT claimed exact on real weights.

## 9. Models (claim only what was run)

| Model / class | Status in this repository | Evidence |
|---|---|---|
| Kimi K3.1 Pro (MoE + KDA + MLA/DSA, language model) | runs whole-model on CPU, real weights; slices in HDL-SIM | `results/kimi_k31/gen_paris*.json`, tests/test_kimi_*.py |
| OLMoE-1B-7B (MoE) | CPU, NDP, engine RTL (16 layers) | tests/test_void_model.py, results/full_model/olmoe_1b_7b_engine.json |
| Qwen2.5-0.5B, OLMo-1B (dense) | CPU and engine RTL | results/full_model/*.json |
| Reasoning models | no separate model run; reasoning = the same decoder (Kimi) | — |
| Vision / audio / multimodal | **not run.** The Kimi checkpoint holds a vision tower (165 tensors, 0.80 GB) and a projector (0.09 GB); VOID executes only `language_model.*` | NOT claimed |

## 10. Hardware path (readiness, nothing fabricated)

| Function | RTL today | Verification | Missing |
|---|---|---|---|
| dynamic task dispatch | `vz_task_pull.sv` (new) | HDL-SIM, FORMAL, SYNTH-EST | cluster-of-pullers top for > 64 units |
| streaming EP dispatch | `vz_ep_dispatch.sv` | HDL-SIM, FORMAL | — |
| NoC (mesh, VC mesh, ring) | `vz_mesh*.sv`, `vz_noc_ring.sv` | HDL-SIM, FORMAL (deadlock) | hierarchical cluster crossbar, hardware multicast tree, barrier tree |
| QMV / MXFP4 / BF16 lanes, DMA | `vz_qmv_*`, `vz_mx_lane`, `vz_dma*` | HDL-SIM, FORMAL | — |
| KDA row-split recurrence | none | ARCH only | per-row delta-rule lane |
| checkpoint / resume | software only | CPU tests | engine state save over DMA |
| FPGA board | wrappers + scripts (`rtl/synth*.sh`) | SYNTH-EST | a board (not purchased) |
| ASIC | none | — | everything after RTL sign-off |

Requirements (ARCH, from §2 / §5): the whole Kimi model resident needs ≈ 1.56 TB of unit memory (256 × 8 GB or
512 × 4 GB); links ≥ 16 GB/s per direction with multicast; a barrier tree; power cannot be stated (no silicon, no
energy counter in this container — reported as null, never estimated as a measurement).

## 11. Blocked on unavailable hardware

Laptop 24 GB + external SSD (H-SSD, H-KIMI), FPGA board, GPU (fair comparison S15 harness), power meter.

## 12. Resume point

1. Finish the measurement chain: BF16 verify diagnosis → parallel static / dynamic on real weights → runtime check → full
   suite per file; fill §7 / §8.
2. Fix the verify discrepancy once located; then rerun `verify_cost` and decide on multi-token adoption.
3. KDA row-split in the real executor (exact; ARCH shows −12 % at 1600 units) and in RTL; hierarchical puller top.
4. Whole-model Q4 token check for the four passing roles.
