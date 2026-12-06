# VOID MULTIPLICATIVE ACCELERATION ENGINE — strategy and ledger (directive 2026-12-05 d)

Date 2026-12-05. Branch `claude/void-zero-memory-computing-qcfhzy`. Tool: `tools/vz_multiplicative.py` →
`results/kimi_k31/multiplicative_ledger.json` / `.md` (every number in the tables comes from that file; re-run the
tool after any new measurement). Labels: CPU (measured here), ARCH (model), PUB (published by others).

**Status of the 1600× ambition: NOT achieved and NOT claimed.** It is a target. This document says where the time is,
what each improvement removes, how they combine, and what bound remains (Amdahl).

## 1. One baseline, one ledger

* **Old baseline (CPU, measured):** one whole-model decode token of Kimi K3.1 Pro, `results/kimi_k31/gen_paris.json`
  (BF16, 93 layers, weights streamed over the network in this 4-core container, greedy " Paris" "." " Paris"):
  **897.8 s** (mean of decode steps 1–2). 1600× of it = **0.561 s per token**.
* **Same test, current code (CPU, measured):** `gen_paris_q8pack.json`, same prompt and container: 843.2 s (1.065×).
* Nothing from a different test is multiplied in. Every later stage is a transformation of ONE explicit state
  (bytes per token, storage bandwidth, compute per category, overlap, tokens per pass), applied in a fixed order;
  each stage acts only on what the previous ones left, so no gain is counted twice. Each stage's individual speed-up
  (alone, on the reference state) and the combined speed-up are both reported; their ratio (interaction) shows when
  gains overlap (< 1) or enable each other (> 1).

## 2. Where the time goes (requirement 2)

Measured per layer on the whole model: memory transfer (expert fetch), weight loading (dense wait not hidden), expert
execution, LM head, residual (synchronisation). The non-expert compute is split into dense / attention / KDA /
routing / quantisation / scheduling by the CPU profile's op shares (ARCH split of a measured total). Table: §M of
`results/kimi_k31/multiplicative_ledger.md`. Reading:

* Old BF16 token: memory transfer 413 s (46 %) and dense matrix compute 357 s (40 %, numpy BF16) dominate.
* Q8 token: the dense matrix time falls to 36 s, but on-the-fly quantisation costs 328 s (39 %) and expert fetch
  455 s (54 %). The pack store (quantise once, store on the SSD) removes the 328 s; it is built (S17/SPEED-B1) but the
  whole-model run here still packs on the fly because the weights come over the network.

## 3. Independent opportunities per part (requirement 3) and integration (requirement 4)

| Part | Engine (directive name) | Mechanism | Status |
|---|---|---|---|
| memory transfer | VOID Memory Acceleration, Expert Intelligence | overlap (S19), cost-aware admission (S25), coalesced / priority I/O, residency | built, measured (CPU) |
| weight loading | VOID Memory Acceleration, Adaptive Precision | Q8 / Q4 pack, residency 14 GiB | built; Q4 quality gate per role |
| expert execution | VOID Compute-in-Memory | weight-stationary row-sharded experts | ARCH (cim_model) |
| dense matrix | Neural Shortcut, Compute-in-Memory | BF16 in place, derived-matrix residency; weight-stationary QMV | prototype (CPU), ARCH |
| attention / KDA | Parallel Execution | dependency graph, critical path | prototype (CPU) |
| routing | Expert Intelligence | own-router predictor for prefetch | built (S25) |
| quantisation | Adaptive Precision | pack once (pack store) | built |
| scheduling / sync | Dynamic Execution | graph scheduler; engine schedule from the compiler | prototype (CPU) |
| all dense bytes | Model Companion + Multi-Token Verification | one dense read per verify pass of k+1 tokens | built; exact on synthetic tests; on real weights T=2–4 differ from the sequential path (max rel err 0.135, `verify_cost.json`; localised to the layer-1 MoE output of the 2nd token, `verify_diag.json`) — NOT claimed exact |

## 4. Combined result and Amdahl (requirements 5–8)

Three platforms, never mixed in one number without saying so:
1. **Container (measured):** M0 → M1 = 1.065×.
2. **Laptop 24 GB + SSD (ARCH; SSD bandwidth 2 / 4 / 7 GB/s and draft acceptance 0.5 / 0.7 / 0.9 are PARAMETERS,
   nothing measured on a laptop):** the platform change alone (network → SSD) gives 12.6–22× over the old baseline
   and is NOT counted as a VOID gain (row L0). The VOID stages then give a further 2.1–3.6×; the token becomes
   **compute-bound at ≈ 19 s on a 4-core CPU** (Amdahl: with I/O at zero the bound is the CPU compute). Combined
   ≈ 42–48× over the old baseline, i.e. ≈ 33× short of 1600×. Multi-token verify is adopted only where it lowers the
   token time; with the worst-case compute assumption it does not at these parameters — the measured verify compute
   ratio (`verify_cost.json`) replaces the assumption when available.
3. **VOID weight-stationary engines (ARCH, `cim_model.json`):** 64 engines at 100 GB/s local memory: ≈ 12.4 ms per
   token (≈ 72,000× the old baseline), 1.3× the PUB GPU TPOT. This is the only configuration in the ledger below the
   1600× line, and it is a model of hardware that does not exist; it needs ≈ 1.48 TB resident across engines.

**What 1600× requires (bound, ARCH):** 0.561 s per token. On a storage-bound machine bytes / bandwidth ≤ 0.561 s means
≤ 3.9 GB per token at 7 GB/s — below the Q4 dense weights alone (31.6 GB) unless ≈ 8+ tokens are accepted per verify
pass AND compute falls ≈ 34× below this CPU. Hence the route: (a) multi-token verify with a good drafter (bytes),
(b) a compute engine instead of the CPU (VOID engines / FPGA), (c) weight-stationary memory for the full jump.

## 4b. Per-role Q4 sensitivity on real weights (CPU, `results/kimi_k31/precision_check.json`)

First 4 layers, prefill + 2 decode tokens, BF16 reference. Route agreement / max hidden error / prefill error:
Q8 98.2 % / 0.135 / 0.0136; Q4 everywhere 96.9 % / 0.165 / 0.064 (fails); kda.qkv 98.4 % / 0.090 / 0.0071;
attn.gate 99.2 % / 0.017 / 0.0074; attn.o 97.4 % / 0.095 / 0.018; moe.latent 97.9 % / 0.113 / 0.020; shared expert
97.9 % / 0.143 / 0.059. The recorded gate (max over phases ≤ 3 × Q8) passes every single role because the Q8 run's own
error is dominated by its last decode token (a routing difference), so the ledger uses a STRICT gate: prefill error
≤ 3 × Q8 prefill and route agreement ≥ Q8 − 0.01 → kda.qkv, attn.gate, attn.o (borderline on routing), moe.latent pass
(−19.67 GB per token, ARCH from the ledger); the shared expert fails. Not adopted until the whole-model token check.

## 5. GPU gap (requirement 1)

No GPU is available and none is purchased: the GPU column uses the PUB row of `docs/VOID_ZERO_GPU_COMPARISON.md`
(8 × GB300, TP8, batch 1, 32 K context, TPOT 9.35 ms) and is a gap indicator only — different hardware, cost and
conditions; NOT a fair comparison. Old baseline gap: ≈ 96,000×. A fair gap needs the same harness (S15) run on a GPU.

## 6. Next measurements that change this ledger

1. `verify_cost.json` (real weights): replaces the worst-case multi-token compute.
2. `precision_check.json`: roles that pass the Q4 slice gate (L4); then the whole-model token check.
3. `exec_arch.json`: X1 / X2 / X5 compute changes on real weights (L3).
4. Laptop + SSD: replace the bandwidth parameter by the measured value (H-SSD, H-KIMI).
5. A drafter acceptance measured on Kimi (RAM-resident drafter) instead of the p parameter.
