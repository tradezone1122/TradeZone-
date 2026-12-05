# External MoE-inference projects — code analysis for VOID ZERO

Date: 2026-12-05. Method: every archive was extracted into its own isolated scratch directory and read **as data**.
No code from these projects was executed, installed, or imported, and **no code was copied into VOID**. Every
idea used in VOID is re-implemented from scratch in VOID's own code and checked against VOID's own measurements
on real Kimi K3.1 Pro weights and routes.

## 0. What was actually received

| requested | received? | archive |
|---|---|---|
| MoE-Infinity | YES | `MoE-Infinity-main.zip` (1,581 files; 193 K lines Python, 50 K lines C++/CUDA, 395 test files) |
| ExpertFlow (DAC) | YES | `expertflow-main.zip` (87 files; 13 K lines Python, no tests) — the DAC 2026 "Predictive Expert Caching and Token Scheduling" code |
| S²-MoE | YES (second delivery, 2 parts) | `S2-MoE-orin` — a llama.cpp fork (434 K lines C/C++/CUDA, 42 K lines Python, 60 test files); bundled GGUF vocab / model binaries skipped |
| StreamEP | PARTLY (second delivery, 3 parts) | `26SOSP-StreamEP-Artifact-main` — README, experiment scripts, interference generator, one routing profile, reference results, and the **sglang baseline** fork. The **StreamInfer** submodule (the StreamEP system itself) is **not in the archive** (`.gitmodules` points to it) |
| ExpertFlow (Apple Silicon) | **NOT RECEIVED** | — |
| (not in the list) Specter (ASPLOS) | YES | `specter_asplos-main.zip` (192 files; 29 K lines Python, 7 K lines CUDA/C++, 31 test files) — speculative decoding + expert offloading |
| (not in the list) awesome-moe-inference | YES | a 483-line reading list (`README.md` only), no code |

The Apple-Silicon ExpertFlow was not received and is not analysed. StreamEP's core algorithm code (StreamInfer) is
missing; its design is taken only from the README and run scripts (§7) and VOID's model of it is its own.

## 1. Licences (checked before anything else)

| project | licence | consequence for VOID |
|---|---|---|
| MoE-Infinity | Apache-2.0 (`LICENSE`, `setup.py`) | code reuse would be allowed with NOTICE + attribution; **not used** — ideas re-implemented |
| ExpertFlow | MIT, © 2026 expertflow-dac | reuse allowed with the copyright notice; **not used** — ideas re-implemented |
| Specter | **no licence file** in the archive (README mentions third-party wheel / dataset licences only) | all rights reserved by default: **no code may be copied**; only published ideas are used, re-derived independently |
| awesome-moe-inference | no licence | list of paper links; used only as a bibliography |
| S²-MoE (`S2-MoE-orin`) | MIT (© the ggml authors; fork of llama.cpp; bundled third-party licences under `licenses/`) | reuse allowed with notice; **not used** — ideas re-implemented |
| StreamEP artifact | **no licence at the root**; the `sglang_dummy_prefill` fork is Apache-2.0 | ideas only; the routing profile (`gating_profiles/*.parquet`) is **not** copied into VOID |

## 2. MoE-Infinity (Apache-2.0)

Python + C++/CUDA. Expert offloading for memory-limited GPUs; HF-compatible path and an OpenAI-style server
(continuous batching, paged KV), DFlash speculative decoding with "route-ahead" prefetch.

| file / module | function | technique | useful for VOID | not transferable | deps | changes for VOID | risk |
|---|---|---|---|---|---|---|---|
| `memory/expert_tracer.py` | records an expert-activation matrix (layer × expert counts) per sequence; keeps a bounded collection | activation-matrix history | a per-request routing history for Kimi (93 × 896) | its GPU tensors / torch | torch, CUDA | numpy on CPU; on HW a small SRAM table | memory: 93×896 floats per trace (333 KB) |
| `expert_tracer.find_most_similar` | finds the stored matrix closest (cosine, layers ≤ current masked) to the current partial matrix | nearest-neighbour route prediction | **testable now** against VOID's real Kimi routes (VOID's earlier predictors reached 46–49 % recall at 16) | — | torch | re-implement in numpy; evaluate on `gen_paris_q8pack.router.npz` | may not beat recency on one prompt; must be measured |
| `memory/expert_predictor.py` | ranks experts of later layers from the nearest trace with a linear layer-distance decay | layer-decayed priority | ranking for a prefetch budget | — | — | same | — |
| `memory/expert_priority_score.py` | eviction score = frequency × layer-topology decay (LRU / LFU variants) | priority-scored eviction | VOID expert cache eviction (Kimi LRU measured 0 % hits; layer-pinned 10–15 %) | encoder/decoder split (Kimi is decoder-only) | numpy | drop encoder half | gain bounded by reuse that exists in Kimi routes |
| `memory/overlap_budget.py` | admits prefetch candidates only within `bandwidth_ewma × (safety × compute_ewma − queue − issue)` bytes; tracks covered / late / uncovered / wasted / cancelled bytes | **cost-aware prefetch admission** | directly matches VOID's "no blind prefetch" decision: prefetch only what fits in the compute shadow, and account wasted bytes | — | none (pure policy) | re-implement as VOID MEMORY INTELLIGENCE admission controller | EWMA tuning |
| `memory/adaptive_memory.py` | bounded controller moving VRAM between experts and KV from miss / pressure signals | feedback budget split | RAM split between resident dense, expert cache and KV inside 24 GB | VRAM / per-GPU | none | per-host RAM | oscillation; needs bounds (it has them) |
| `memory/adaptive_precision_policy.py` | promote / demote experts between formats by hotness, within a byte budget | adaptive precision | VOID ADAPTIVE PRECISION (hot experts higher precision) — only with a quality gate | its formats / kernels | — | VOID Q4/Q8/MXFP4 formats | quality: Kimi experts are MXFP4 already; down-quantising them is a model change |
| `spec_decode/_prefetch_route.py` | union of routed experts over a speculative block; coverage and wasted (rejected-token) sets | route-ahead set math | the exact metric for VOID multi-token verify (bytes of the union, waste from rejected tokens) | — | torch | numpy (VOID already has the union curve) | — |
| `distributed/expert_executor.py` | dispatches tokens to experts across GPUs / RPC workers | expert parallelism | concept only; VOID has its own multi-engine EP (HDL-SIM) | NCCL / CUDA | — | — | — |
| `core/` C++/CUDA engine, `extensions/kernel` | pinned-memory transfer engine, fused MoE kernels, FP4 dequant | GPU kernels | nothing directly (no CUDA in VOID's execution path) | all of it | CUDA | — | — |
| tests (395) | unit + integration | — | test ideas: coverage/waste accounting, admission budget properties | GPU tests | — | — | — |
| benchmark | GPU throughput / latency | — | metric definitions only | — | — | — | — |

## 3. ExpertFlow — DAC 2026 (MIT)

Python / PyTorch on CUDA, offloading for Switch, Mixtral, Qwen-MoE, DeepSeek-MoE.

| file | function | technique | useful for VOID | not transferable | deps | changes | risk |
|---|---|---|---|---|---|---|---|
| `predictor.py` | a T5-small encoder-decoder whose head outputs `num_moe_layers × num_experts` logits per token: the **whole routing path predicted from the input tokens** | learned routing-path predictor (RPP) | VOID EXPERT PREDICTOR candidate: predict all 92 layers' experts for the next token before the model runs | trained weights are per model (none for Kimi) | transformers, torch | train a small VOID predictor on Kimi traces (needs many real routes; one prompt is not enough) | training data volume: real Kimi traces cost ~1 min per token here |
| `preprocess/*` | generates routing traces, trains the predictor | data pipeline | the recipe: traces → (token, layer, experts) labels | HF datasets | — | VOID trace dumps already exist (`router.npz`) | — |
| `expert_cache.py` `ExpertCache` | on-demand LRU per eviction group (= layer) | LRU per layer | same as VOID's measured LRU (0 % hit on Kimi decode) — confirms the measurement, nothing new | — | torch | — | — |
| `expert_cache.py` `ExpertFlowExpertCache` | prefetches the predicted path, on-demand stream with high priority for misses | predicted prefetch + priority miss stream | **two-priority I/O queue**: misses (demand) ahead of prefetch | CUDA streams | torch | VOID I/O queue: demand pool + prefetch pool with demand preemption | — |
| `scheduler.py` | balanced k-means over routing-path similarity to batch tokens / requests with similar experts | **routing-similarity batching** | multi-user throughput: group requests that share experts so one fetch serves many | batch-1 laptop gains nothing | torch | VOID ADAPTIVE SCHEDULER for the server / multi-engine case | changes latency per user; must report per-user and system numbers separately |
| benchmark | offload vs no-offload throughput | — | metric definitions | — | — | — | no tests in the repo |

## 4. Specter — ASPLOS (no licence: ideas only)

Python + CUDA (Marlin W4A16), single A100, batch 1: quantized INT4 draft model + FP16 target, experts offloaded.

| module | function | technique | useful for VOID | not transferable | changes | risk |
|---|---|---|---|---|---|---|
| `speculative_inference_controller/state.py` | draft proposes, target verifies, KV cropped to the accepted boundary | draft-and-verify with KV rollback | VOID SPECULATIVE VERIFIER: Kimi KDA state + MLA cache rollback (KDA is recurrent: needs state snapshots, not a crop) | GPU KV | design KDA snapshot per draft position | KDA state is 69 layers × 96 heads × 128 × 128 fp32 = 434 MB per snapshot (from the checkpoint config) |
| `model_init.py` | draft = target with **routed experts INT4**, sharing router, attention and shared experts with the target | self-draft from the target (no separate model) | a Kimi self-drafter: same dense weights (already resident), experts at lower precision or from a small cached subset | GPTQ / Marlin | VOID Q4 experts or "cached-experts-only" draft | draft quality on Kimi unknown → measure acceptance |
| `predictive_io_orchestrator/pattern_analyzer.py` + `routing_hooks.py` | accumulates the **draft's routing** while drafting; ranks experts per layer | draft routes predict target routes | the strongest predictor class: routes of the draft tokens are the routes the verify pass will need | GPU | VOID: union of draft routes per layer → verify prefetch list | precision depends on draft fidelity |
| `prefetch_planner.py` | cold start (observe 20 % of draft), then prefetch chunks sized by **measured bandwidth × draft time**, final cleanup stops lookahead | bandwidth-aware chunked prefetch | same principle as MoE-Infinity's overlap budget; for VOID with SSD bandwidth | CUDA events | VOID timing with `perf_counter` + EWMA | — |
| `predictive_io_orchestrator/expert_cache.py` | slot cache per layer; **verify runs resident experts first, then loads misses** | resident-first ordering | VOID S19b: compute experts in arrival order while keeping the reduction order fixed (bit-identical) | — | done in VOID (see §6) | — |
| `depth_profiler.py` | chooses draft depth by **measured TPOT**, not acceptance | measurement-based depth | VOID adaptive draft size: stop speculation when it costs more than it saves | — | — | — |
| `benchmarks/oracle.py` | replays recorded target routes with controlled prediction errors | oracle sensitivity study | VOID can do the same offline on real routes (cheap) | — | — | — |
| tests (31) | runtime + kernels | — | test design | CUDA tests | — | — |

## 5. awesome-moe-inference

A bibliography (483 lines). It lists, among others, MoE-Infinity (arXiv 2401.14361), ExpertFlow (arXiv 2410.17954,
an earlier paper than the DAC code), fMoE, DAOP, HOBBIT (mixed-precision expert offloading), and the Mixtral
offloading paper. No code; used only as a source list.

## 6. S²-MoE (MIT) — expert-sparse self-speculation with SSD experts (llama.cpp fork)

Single-request, greedy, CPU / CUDA / Jetson Orin; validated on hybrid recurrent + attention MoE models (Qwen3-Next,
Qwen3.5-MoE: Gated DeltaNet + full attention, like Kimi's KDA + MLA).

| file / module | function | technique | useful for VOID | not transferable | changes for VOID | risk |
|---|---|---|---|---|---|---|
| `examples/speculative-next/*`, `docs/qwen3next-self-spec.md` | draft = the TARGET with fewer routed experts (`--draft-expert-topk`); recurrent layers, attention, shared experts always run | **expert-sparse self-draft** | VOID TOKEN DRAFTER option with no extra model; implemented as `draft_experts` in `tools/vz_kimi_real.py` | ggml graphs | done (draft path only) | on a storage-bound machine every draft token re-reads Kimi's dense weights → bytes model says it LOSES (§8) |
| routing capture (`llama_get_last_moe_topk`) | the draft still computes the full router → records the target's top-k | **routing capture = verify prefetch list** | VOID EXPERT PREDICTOR from the draft pass; measured on real Kimi weights (`selfdraft_d*.json`) | — | done (routes recorded before trimming) | recall depends on draft hidden-state drift |
| `examples/speculative-next/s2moe.h` `prune_policy` | keep a draft token only if path probability × TPOT / incremental cold-expert I/O time ≥ threshold; resident experts cost 0; budget and depth caps | **I/O-cost-aware draft pruning** | VOID `ByteCostDraftGate` (`tools/vz_spec_policy.py`, tests) | — | re-implemented in Python, own tests | thresholds need calibration on the laptop SSD |
| `MOE_UTILITY_SPEC.md`, `examples/speculative/speculative.cpp` (Cascade) | test K ∈ {0, 1, cap/2, cap}, pick by measured tokens per verify time, set phase, back-off when K = 0 | **utility-driven draft length** | VOID `AdaptiveDraftLength` (measured time, not acceptance) | — | re-implemented, tests | noisy timings need enough samples |
| hybrid state snapshots, verification-prefix history | recurrent state restored to the accepted prefix; staged path verification for trees | **recurrent-state rollback** | needed for Kimi KDA (434 MB per full snapshot) | — | design (speculative doc) | memory inside 24 GB |
| `--ssd-moe`, `--memory-budget-mib`, `--hot-experts`, aligned `O_DIRECT` reads | non-routed weights resident; whole expert bundles (gate/up/down) selected within the budget; cold experts read by direct I/O | **budgeted partial expert residency + direct I/O** | VOID residency planner covers dense; expert bundles + O_DIRECT = VOID "expert packs" item | CUDA path | design (memory doc) | Kimi dense (58 GB) does not fit 24 GB, unlike Qwen3.5-35B |
| `--moe-reuse-runtime` | bias verification routing toward experts already loaded | **reuse-aware gating** | NOT adopted for Kimi: it changes the target's output (the repo itself marks it approximate) | — | — | quality |
| tests (`test-hybrid-placement`, `tests/test-hybrid-ssd.py`) | placement offsets, budget selection, zero / partial / full acceptance, exact-mode token match | test design | VOID test pattern: exact-mode token match vs plain decoding | CUDA | — | — |

## 7. StreamEP (SOSP'26 artifact; core code missing)

| part | what it is | useful for VOID |
|---|---|---|
| README + `experiment_utils/*/run_head_streaminfer.sh` | StreamInfer: **barrier-free distributed MoE decoding**; attention and expert workers separate (`MAX_BATCH_SIZE_ATTN` / `_EXP`), bounded in-flight sends (`MAX_PENDING_SENDS`), a "defrag" unified scheduler with look-ahead / look-back steps and weight decay; replays real routing profiles | the design principle only: no per-layer global barrier; queues per engine; VOID model `tools/vz_ep_stream_sim.py` (§8) |
| `interference_gen/` (C + Python, UCX) | trace-driven network-interference generator (sends at link capacity − measured workload bandwidth) | the evaluation idea: VOID's simulator models interference as per-task lognormal slow-downs |
| `sglang_dummy_prefill` (Apache-2.0) | the baseline: expert-parallel sglang with dummy KV / weights | nothing (GPU serving stack) |
| `gating_profiles/*.parquet`, `reference_results/` | GPT-OSS-120B routing replay, published curves | not used (no licence; VOID uses its own Kimi routes) |

## 8. What VOID built / measured from the second delivery

| item | result | label |
|---|---|---|
| Expert-sparse self-draft in the Kimi executor (`draft_experts`) + unit test | full routes recorded, only D experts computed | CPU |
| Self-draft on real Kimi weights (D = 4, 2; control D = 16) | `results/kimi_k31/selfdraft_d*.json` | CPU |
| Self-draft vs RAM-resident drafter bytes model | self-draft 0.53–0.98× (a loss) at p 0.5–0.9, k 1–5; RAM-resident drafter 1.3–2.1× | ARCH |
| `ByteCostDraftGate`, `AdaptiveDraftLength`, `VerifyByteModel` + 5 tests | policy units | — |
| Barrier vs streaming EP on real Kimi routes | weights resident on engines: streaming 1.15–1.69× (more with interference); weights re-read per micro-batch: streaming 0.29–0.72× (a loss) | ARCH |

## 9. Best techniques for VOID (ranked by what VOID's own measurements say)

| rank | technique (source idea) | VOID engine | applies now? | needs | status |
|---|---|---|---|---|---|
| 1 | **Non-blocking expert fetch; resident / arrived-first compute with fixed reduction order** (Specter resident-first; MoE-Infinity overlap) | VOID MEMORY (S19 / S19b) | yes | nothing | S19 done and measured; S19b next |
| 2 | **Draft-route-driven verify prefetch + multi-token verify** (Specter) | VOID TOKEN DRAFTER + SPECULATIVE VERIFIER + EXPERT PREDICTOR | yes on CPU, after a drafter exists | a drafter (DSpark preview config read as data; or a self-draft from Kimi's own dense weights) | bytes model: 1.64–2.5× fewer bytes/token (ARCH) |
| 3 | **Cost-aware admission (bandwidth × compute shadow, wasted-byte accounting)** (MoE-Infinity overlap budget, Specter planner) | VOID MEMORY INTELLIGENCE | yes | nothing | next after S19b |
| 4 | **Nearest-trace route prediction** (MoE-Infinity tracer) | VOID EXPERT PREDICTOR | yes — offline on real Kimi routes | more prompts for a fair test | to measure (expect ≤ earlier 46–49 % recall on one prompt) |
| 5 | **Learned routing-path predictor** (ExpertFlow RPP) | VOID EXPERT PREDICTOR | no — needs many real Kimi traces to train | trace corpus (laptop / SSD) | design only |
| 6 | **Priority-scored eviction / layer-pinned cache** (MoE-Infinity) | VOID MEMORY | yes | — | Kimi reuse is low (LRU 0 %, pinned 10–15 %): small expected gain |
| 7 | **Two-priority I/O queue** (ExpertFlow on-demand stream) | VOID I/O queue | yes | — | design; matters once prefetch is enabled |
| 8 | **Routing-similarity batching** (ExpertFlow scheduler) | VOID ADAPTIVE SCHEDULER / multi-engine | server only | multi-user workload | design |
| 8b | **Barrier-free streaming EP** (StreamEP principle) | VOID MULTI-ENGINE | on VOID hardware with engine-resident weights | multi-engine RTL queues | ARCH 1.15–1.69× |
| 2b | **I/O-cost draft gate + utility-driven K** (S²-MoE / Cascade) | VOID SPECULATIVE | yes | drafter | policy units done |
| 2c | **Expert-sparse self-draft** (S²-MoE) | VOID TOKEN DRAFTER | only where dense weights are in fast memory | VOID hardware | laptop: loses (ARCH) |
| 9 | **Adaptive precision by hotness** (MoE-Infinity) | VOID ADAPTIVE PRECISION | only with a quality gate | quality harness (S15) | design |

Not adopted: anything CUDA / NCCL / NVSHMEM / Marlin specific; the T5 predictor weights (other models); the server
stack (VOID has its own runtime).
