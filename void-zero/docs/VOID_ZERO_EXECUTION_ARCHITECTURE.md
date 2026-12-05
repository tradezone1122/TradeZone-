# VOID ZERO — execution architecture for Kimi K3.1 Pro (directive 2026-12-05 c)

Date 2026-12-05. Branch `claude/void-zero-memory-computing-qcfhzy`. Labels: CPU (this 4-core container, real Kimi
weights), ARCH (model from exact shapes), HDL-SIM, FORMAL, SYNTH-EST. **No hardware result, no tokens/s, no GPU-parity
claim.** Every prototype below either keeps the computation identical (bit-identical or fp-tolerance checked) or is
measured against the BF16 reference; nothing skips a layer.

## 0. Where the time and bytes go (diagnosis this prototype work starts from)

| Item | Value | Label | Source |
|---|---|---|---|
| Dense weights per decode token (BF16 / Q8 / Q4) | 111.52 / 59.42 / 31.55 GB | ARCH | `results/kimi_k31/byte_ledger.json` |
| Routed experts per decode token (16 × 92 layers, MXFP4) | 25.83 GB | ARCH | same |
| Q8 dense shares | kda.qkv 32.7 %, shared expert 21.8 %, attn.gate 14.7 %, attn.o 14.7 %, moe.latent 8.5 % | ARCH | same |
| Laptop (24 GB RAM, 14 GiB resident, Q4) | 42.3 GB streamed per token | ARCH | residency planner |
| Smoke decode in this container | CPU utilisation 0.33, I/O-bound | CPU | `results/bench/kimi_bench_smoke.json` |

Conclusion that frames everything below: on a CPU + SSD machine the token time is set by **bytes moved**, not by
arithmetic. A radical jump must therefore (a) move fewer weight bytes per token (multi-token verify, lower precision
where quality allows) or (b) stop moving weights at all (weight-stationary / compute-in-memory). Compute-side
reorganisation (X1, X2, X5) is necessary for the VOID engines but small on the laptop.

## X1 — VOID NEURAL SHORTCUT ENGINE (reuse, remove repeated computation)

**Idea.** Find computation that is repeated per token although its inputs do not change, and keep its result in a
compute-ready form. Two candidates found in the real executor:
1. the BF16 router / small BF16 matrices were widened to fp32 on every call (copy + convert per token) → new C kernel
   `vz_matmul_bf16` reads BF16 in place (16-lane fp32 accumulation, OpenMP over rows);
2. MLA's absorbed matrices `W_uk`, `W_uv` were re-derived from `kv_b_proj` on every token → kept resident once derived
   (`self.derived`). This is the same data, so outputs are unchanged apart from fp summation order in (1).

Rejected as unsafe without a quality gate: skipping layers, reusing hidden states across tokens, caching router
decisions — each changes Kimi's behaviour and is not done.

**Measured.** Router BF16 cost before X1 ≈ 15 ms per layer (CPU) → the ceiling of this shortcut is ≈ 0.5 s per token
(ARCH, 93 layers) against minutes per token of I/O here. Real-weight result: §X-results (`exec_arch.json`).

**RTL.** None new: the VOID QMV already consumes BF16 natively; the MLA absorbed matrices become a resident program
constant in the engine's local memory (compiler change only).

## X2 — VOID PARALLEL THINKING ENGINE (reorganise Attention / MoE / KDA)

**Idea.** Kimi's blocks are written as a sequence, but most of their operations are independent. In one KDA block the
q / k / v / f_a / beta / g projections all read the same input; only conv → linear attention → gated norm → o_proj
is a true chain. In the MoE, the 16 routed experts and the shared expert are independent; in MLA the indexer and the
latent projections are independent. The prototype expresses the KDA block as a dependency graph (identical operations;
X5 runs it) and measures serial time, critical path and wall time per block.

**Applicability.** Exact (no change to results). Gain on a CPU is bounded because the matrix kernels are already
OpenMP-parallel inside; on VOID engines the critical path is the bound when each independent node gets its own engine
(ARCH).

## X3 — VOID MODEL COMPANION (draft + verify)

**Built and tested** (earlier commits): multi-token verify with per-token KDA state / conv snapshots and `rollback(a)`
(`tests/test_multitoken.py`), draft engine v0 = prompt-lookup n-gram drafter with zero weight bytes, and an exact greedy
speculative loop (`tools/vz_draft_engine.py`, `tests/test_draft_engine.py`): the output equals plain greedy decoding by
construction and by test. Expert-sparse self-draft on real weights: §X-results.

**Why it is the largest software lever on the laptop.** One verify pass over T tokens reads the dense weights once
(31.6–59.4 GB) instead of T times; only the routed-expert union grows. Verify cost on real weights: §X-results
(`verify_cost.json`). A whole-model net speedup still needs a run with real acceptance rates; not claimed.

## X4 — VOID COMPUTE-IN-MEMORY (weights never move)

**Idea.** Every matrix lives row-sharded in the local memory of S engines that compute next to it. Per matrix and
token only the input vector (broadcast) and output rows (gather / reduce) move over the NoC.

**Measured model (ARCH, exact shapes, real routes, `tools/vz_cim_model.py` → `results/kimi_k31/cim_model.json`).**

| | 16 engines | 64 engines | 256 engines |
|---|---|---|---|
| bytes moved per token, move-weights (Q4 dense + MXFP4 experts) | 57.33 GB | 57.33 GB | 57.33 GB |
| bytes moved per token, weight-stationary (NoC activations) | 354.7 MB | 1,185.4 MB | 4,508.4 MB |
| reduction | 162× | 48× | 13× |
| token time bound, 100 GB/s local per engine, 100 GB/s NoC, 1 µs sync | 36.4 ms | 12.4 ms | 45.6 ms |
| same at 400 GB/s local | 9.5 ms | 12.4 ms | 45.6 ms |

Findings:
* **Whole-expert placement (EP) is 3–20× slower than row-sharding each expert** on real routes, because the 16 active
  experts land unevenly on engines → design decision: shard experts by rows across engines.
* Beyond ≈ 64 engines the NoC activation traffic dominates (fan-out of every vector) → 64 engines is the knee for
  this model; larger systems need hierarchical multicast.
* **Capacity is the cost:** weight-stationary needs the whole model resident: 1,446.5 GB of MXFP4 experts + 31.5 GB
  Q4 dense. This is a multi-board system, not the laptop (any GPU system serving this model must hold it too).

**RTL changes needed (not yet built):** row-sharded QMV with a partial-sum reduce path; activation multicast on the VC
mesh (exists for flits, needs per-layer fan-out); per-engine resident weight store with ECC; `vz_ep_dispatch` (FORMAL)
re-targeted from whole-expert to shard dispatch.

## X5 — VOID DYNAMIC EXECUTION ENGINE (schedule by dependencies)

**Built:** `tools/vz_dyn_exec.py` — each node starts when its inputs exist, on a worker pool; records serial time,
critical path and wall. Tests (`tests/test_dyn_exec.py`, 3): dependency order, error propagation, and identical results
to in-order execution. Connected to the real executor: `KimiReal.kda_graph` (used when `kda_workers` is set; disabled
during multi-token verify so snapshots stay exact).

**RTL.** The same graph is what the VOID compiler should emit as an engine schedule (node → engine, edge → NoC
message); the multi-engine top already supports resident programs and EP dispatch. Not yet done: compiler pass.

## X-results — real-weight measurements (CPU, first 4 layers, weights memoised, compute only)

Pending: `tools/vz_kimi_exec_arch.py` (X1 / X2 / X5 on real weights) runs after the real-weight measurement queue; the prototypes (`vz_dyn_exec`, `kda_graph`, `vz_matmul_bf16`) are tested in the development worktree and merged with that result.

## Other unconventional directions considered

| Direction | Status | Reason |
|---|---|---|
| Weight-stationary multi-engine (X4) | modelled, decision recorded | only route to ms-scale tokens; needs capacity |
| Multi-token verify + drafter (X3) | built, tested | divides dense bytes per token by tokens accepted per pass |
| Per-role Q4 where routing is unchanged | measured (precision check) | bytes; needs whole-model token check |
| Layer skipping / early exit | rejected | changes Kimi's behaviour |
| Expert-history prediction | rejected (22–32 % recall) | `trace_predict.json` |
