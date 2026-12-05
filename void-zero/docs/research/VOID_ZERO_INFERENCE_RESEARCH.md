# VOID ZERO — inference research for Kimi K3.1 Pro (PHASE 1)

Date 2026-12-05. Labels: **PUB** = published by the cited authors (not reproduced here); **CPU** = measured in this
repository on the 4-core container; **ARCH** = arithmetic / model from measured inputs. Nothing below is a VOID
hardware measurement and nothing claims parity with or superiority over a GPU.

## 0. How this was researched (and its limits)

* Primary texts read in full or by section (downloaded as data, converted to text, not executed): DSpark
  (arXiv 2607.05147), DeepInfer-Mac (arXiv 2610.36564), SpecPrefetch (2607.24787), Prefetch-Steered Routing
  (2610.34721), SPICE (2608.21240), FlashMoE (2601.17063), "SSD offloading ... considered harmful in energy
  efficiency" (2508.06978), vLLM "Day-0 support for Kimi K3.1 Pro" (2026-11-04), vLLM / Inferact speculative decoding
  post (2026-12-01), vLLM "Kimi K3 performance optimizations" (2026-09-13), the vLLM recipe page for Kimi-K3.1-Pro.
* From search results only (pages not read in full; facts marked *snippet*): KTransformers (SOSP '25), SGLang SSD
  Expert Pack (lmsys, 2026-08 — the page did not download), flash-moe, SP-MoE (2510.10302), MoE-SpeQ (2511.14102),
  Lightseek TokenSpeed, Nebius Vera Rubin, Artificial Analysis.
* Not studied from source: TensorRT-LLM, NVIDIA Dynamo, AMD ATOM code (hosts not reachable from this environment;
  only what the vLLM posts state about NVIDIA / AMD paths is used). This is a gap, listed in §6.

## 1. Kimi K3.1 Pro — facts that drive the design

PUB (vLLM day-0 post; consistent with this repository's own config and real-weight runs):

| item | value |
|---|---|
| parameters | 2.8 T total, 104 B active per token (multimodal MoE, 1 M context) |
| layers | 93 = 69 KDA (linear attention, recurrent state) + 24 MLA full attention, each with a DSA indexer |
| DSA indexer | 32 heads × 128 dims, FP8 keys (132 B / token with scale; MXFP4 option 68 B), keeps top-2048 tokens |
| MoE | 896 experts, 16 active, MXFP4 |
| KV per token (24 DSA layers) | 16,992 B (FP8 latent + FP8 index keys); 10,080 B (NVFP4 latent + MXFP4 keys) |
| official speculator | `Inferact/Kimi-K3.1-Pro-DSpark-preview`, 5 dense decoder layers, proposes 7 tokens per forward; served with 5 speculative tokens |

CPU (this repository, real weights): per decode token 109.2 GB dense BF16 → 58.0 GB with VOID Q8G64 + outlier split
(same greedy tokens), plus 25.8 GB of routed experts (16 × 92 layers × 17.5 MB). Compute is ≈ 2 % of a decode token on
layers 0–3; weight movement is the rest (`docs/KIMI_SPEED_BOTTLENECKS.md` §6).

## 2. Reference performance points (PUB — conditions differ, never compare across rows)

| system | setting | number |
|---|---|---|
| 8 × GB300, vLLM, TP8 | concurrency 1, 32 K context, no speculation | TPOT 9.35 ms (≈ 107 tok/s per user); fused decode path, DCP8: 5.96 ms |
| 8 × GB300, vLLM, TP8 | batch 1, DSpark preview, 7 draft tokens, GSM8K, T = 1.0, top-p 0.95 | mean acceptance length 4.597; 3.0× decode speedup |
| GB300, vLLM | SemiAnalysis AgentX, 4 spec tokens, *synthetic* AL 3.36 | up to 375.9 tok/s per user; 37.8 K tok/s per GPU at the throughput end |
| Rubin, vLLM | AgentX, 7 spec tokens, synthetic AL 3.84 (≤ c64) | up to 815.6 tok/s per user; 68.7 K tok/s per GPU |
| MI355X, vLLM | 8K/1K, TP8/DCP8, c16 | median TPOT 22.1 ms |
| MacBook Air M4, 24 GB (DeepInfer-Mac) | a DIFFERENT model (DeepSeek-V4.1-Flash, 750B-class, 6 of 384 experts, 40 layers), 338 GiB checkpoint on the internal SSD, 7.6 GiB resident | 0.21–0.72 tok/s decode; TTFT 309 s for a 3,764-token prompt; peak footprint 16.73 GiB |
| public Kimi K3.1 Pro API (Artificial Analysis) | hosted service | 31 tok/s (*snippet*) |

The AgentX numbers use synthetic acceptance and an agentic mix; they are not comparable to a chat prompt or to the
batch-1 TPOT row. The only fair reference for VOID will be a run of the fixed benchmark (`docs/VOID_ZERO_GPU_COMPARISON.md`)
with identical model, weights, precision, prompt, lengths, sampling and concurrency on both sides.

## 3. Techniques — mechanism, cost, fit for VOID

Each entry: what it solves · how · memory / compute · strengths / weaknesses · VOID fit (CPU now / RTL later / needs
a GPU?) · estimate (ARCH) separate from measurement.

### 3.1 Speculative decoding: DSpark (semi-autoregressive drafter + confidence-scheduled verification)
* **Solves:** one target forward per token. **How (PUB, paper read):** a parallel backbone (DFlash) drafts a whole
  block in one forward; a light sequential stage adds a prefix-dependent transition bias so later block positions
  condition on earlier draft tokens (fights "suffix decay"); a confidence head (linear + sigmoid on the backbone hidden
  state and a Markov embedding of the previous draft token) predicts the survival probability of each position given
  its prefix was accepted, trained against the analytical acceptance rate (1 − total-variation distance); a
  hardware-aware prefix scheduler picks per-request verify lengths from those confidences and the engine's profiled
  step-time curve. Training: target frozen; the drafter shares the target's embedding and LM head (frozen); losses =
  cross-entropy + distribution matching + confidence, position-weighted; data = prompts of Open-PerfectBlend with
  responses regenerated by the target. Verification is the standard speculative rule, so the target distribution is
  preserved. **Reported:** +60–85 % per-user speed vs MTP-1 at matched throughput in DeepSeek-V4 serving.
* **Memory / compute:** drafter of 5 dense layers for Kimi (size not stated on the pages read; to be read from the
  checkpoint config); its embedding / LM head are Kimi's (shared, already needed).
* **VOID fit — the strongest lever found.** On VOID the decode is bound by bytes, not FLOPs. Verifying w tokens in one
  Kimi forward reads every dense weight once for all w, and each MoE layer reads the union of their experts.
  Measured on real routes (`tools/vz_kimi_specverify_model.py` → `results/kimi_k31/specverify_bytes_model.json`,
  ARCH): experts per layer for a window of w consecutive tokens = 16.0 / 27.4 / 38.1 / 47.8 / 59.1 / 69.0 (w = 1…6).
  Bytes per accepted token: w = 2, AL 2 → 51.1 GB (**1.64×** fewer than 83.9); w = 5, AL 4.6 → 33.4 GB (**2.5×**);
  with the 14 GiB residency plan 30.1 GB. With AL ≈ 1 it is a LOSS (0.5–0.8×): verify length must be chosen by
  expected bytes per accepted token, not fixed. Needs no GPU: the drafter is small (runs on CPU now; VOID QMV later),
  the verify pass is VOID's existing T > 1 forward.
* **VOID-specific design (original, not a copy):** a *byte-cost-aware* verify scheduler — choose w per step to
  minimise (dense_bytes_not_resident + expected_union_experts(w) × expert_bytes) / E[accepted | confidences], using
  VOID's own measured union curve and residency state instead of a GPU step-time profile.

### 3.2 Multi-token / MTP heads, EAGLE-3, draft-and-verify in general
* Same verification principle; EAGLE-3.1 MTP drafts exist for Kimi-K3 (not K3.1 Pro) (*snippet*). For VOID they are
  interchangeable drafters behind the same verify engine; the DSpark preview is the only K3.1 Pro drafter found.

### 3.3 MoE expert prediction / speculative expert prefetch
* SpecPrefetch (PUB): a shared light adapter predicts next-layer experts **for transfer only**; the native router still
  decides execution, so mistakes cost bandwidth, never quality; a window-aware scheduler admits only feasible
  transfers. DeepInfer-Mac (PUB): next-layer router predictor, *demand-first* (guesses issued only after the current
  layer's demand reads), low cache-insertion priority → +21.0 % decode throughput for +5.4 % expert bytes on the 24 GB
  laptop. SPICE (PUB): draft-model-based prediction + approximation of misses (changes outputs). Prefetch-Steered
  Routing (PUB): biases routing toward the logical cache — changes the model's routing; quality deltas reported small
  but non-zero.
* **VOID measurement (CPU, real Kimi):** the next layer's real router on earlier activations gives recall 45.8–48.7 %
  at 16 and 64–74 % at 48 (`results/kimi_k31/route_predict.json`). Blind top-16 prefetch would waste ≈ 52 % of what it
  reads. **Fit:** only the *demand-first, low-priority, idle-bandwidth* variant is compatible with VOID's measured
  numbers (it can only use bandwidth the demand stream leaves idle). Router-changing variants (PSR, SPICE
  approximation) are excluded unless a quality test passes — the router is kept exact (rule).

### 3.4 Expert caching / layer-pinned caching
* FlashMoE (PUB) learned recency+frequency replacement: up to +51 % hit rate over LRU / LFU on edge setups.
  DeepInfer-Mac: bounded LRU tied to buffer lifetime. **VOID (ARCH replay of real routes):** LRU 0 % within 4–16 GB
  (cyclic sweep of 25.8 GB per token), layer-pinned 10–15 % at 12–16 GB. Dense residency gives 100 % reuse per byte and
  comes first (R1, done). A learned policy is worth testing only on a long real trace (needs more decode tokens).

### 3.5 Asynchronous expert loading, compute / I/O overlap (S19)
* Every system read (DeepInfer-Mac, SpecPrefetch, KTransformers) issues expert reads as soon as routing is known,
  computes resident / already-arrived experts while the rest arrive, and keeps the next layer's dense reads in flight.
  VOID today blocks on the whole expert set after routing (`tools/vz_kimi_real.py ffn`). **Fit:** pure software,
  exact; first item to implement (§5).

### 3.6 Weight streaming layout (expert packs, direct reads into compute buffers)
* SGLang Expert Pack (*snippet*): one contiguous block per (layer, expert) on NVMe. DeepInfer-Mac: one contiguous
  record per expert in the consumer's layout, read directly into its compute buffer, uncached reads (no page-cache
  second copy). **VOID:** PackStore already stores one file per dense tensor in the kernel layout; experts are still
  read from checkpoint shards. An *expert pack* (one record per expert: codes + E8M0, 4096-aligned, O_DIRECT) matches
  the zero-copy MX descriptor added in phase V and the existing O_DIRECT ring of `src/vz_llm.c`.

### 3.7 MXFP4 / MXFP8 / BF16 / FP8 execution
* GPU paths use native FP4 / FP8 tensor instructions (vLLM: MXFP4 indexer keys, FP8 / NVFP4 latent). **VOID:** MXFP4
  matmul exists (C kernel + QMV unit, formally verified lane); BF16 runs as 4 Q4 planes on the engine; dense weights
  use Q8G64 + outlier split. MXFP8 for dense is a candidate (8.25 bit, no per-group min) — to be measured against Q8G64
  with the same end-to-end test before adoption.

### 3.8 Sparse attention / DSA indexer
* PUB: the indexer scans all past index keys (132 B or 68 B each) and attention reads only 2,048 latents; at long
  context ≈ 23 % of dense MLA bytes. At ≤ 2,048 positions DSA selects everything (VOID item S9 / A6 open). For a
  single-user laptop with short-to-medium contexts the KV traffic is small next to the 58 GB of weights; DSA work is
  a later item.

### 3.9 KDA recurrent state
* 69 layers × 96 heads × 128 × 128 fp32 = 434 MB per request (ARCH from the config): constant in context length, kept
  in RAM; the delta-rule cost measured 0.9 s per token on this CPU (model total, ARCH). Not a bottleneck now.

### 3.10 Persistent kernels, kernel fusion, multi-engine scheduling
* vLLM's fused decode path (+1.2–1.6×) and AMD's persistent monokernel (TPOT 6.02 → 4.40 ms) remove launch overhead
  and overlap MoE weight loading with reductions — a GPU-launch-overhead problem. On VOID CPU the equivalent overhead is
  Python glue (≈ 0.6 s per token, ARCH); on the VOID engine it is the sequencer program (already resident programs,
  multi-engine EP over the VC mesh). Relevant for the RTL phase, not the laptop bottleneck.

### 3.11 Quality-preserving compression
* VOID: Q8G64 + outlier split validated end to end (same tokens); Q4 per tensor by sensitivity is the next step
  (adaptive precision engine, §4E). DeepInfer-Mac uses 2–4-bit experts by layer (lossy; not adopted — experts stay the
  checkpoint's MXFP4).

### 3.12 External-storage inference, energy
* PUB: SSD-offloaded MoE decode costs up to 12× the HBM-baseline energy per token (DeepSeek-R1 analysis); prefetching
  hides latency but not energy. VOID consequence: bytes per token is also the energy lever; any energy claim needs a
  meter on the laptop (none here).

### 3.13 CPU / NDP / accelerator heterogeneous execution
* KTransformers (PUB, *snippet*): hot experts on GPU, cold on CPU AMX kernels with pre-arranged tile layouts, async
  CPU–GPU scheduling. VOID's analogue: dense on the VOID engine / CPU, experts near storage (NDP research line of
  VOID); no GPU needed.

## 4. VOID helper models / engines — research directions (none claimed to work yet)

| | purpose | size / data | build | integration | status |
|---|---|---|---|---|---|
| **A. VOID DRAFT** | k candidate tokens per step | first: the published 5-layer DSpark preview (read its config as data; implement its forward natively — no remote code); own drafter later: distilled from Kimi outputs on open prompts | port forward → measure acceptance on real Kimi | verify engine = Kimi forward with T = k+1 + standard acceptance rule | not started; next after S19 |
| **B. VOID EXPERT PREDICTOR** | next-layer experts for transfer only | 0 parameters (Kimi's own next router, measured recall 46–49 %); small adapter later | demand-first, idle-bandwidth only, stop when wasted bytes > saved wait | I/O scheduler of the expert fetcher (S19) | measured; gated by S19 |
| **C. VOID ROUTING INTELLIGENCE** | load order / scheduling from routing statistics; router never changed | real route traces | trace mining (union curves, reuse, layer correlation) | fetch ordering, residency planner | union / reuse curves measured |
| **D. VOID MULTI-TOKEN ENGINE** | verify k tokens in one pass, dense read once | none | the existing T > 1 forward + byte-cost-aware length scheduler | VOID CORE (QMV with T rows), DATA ENGINE (union expert fetch) | modelled (§3.1) |
| **E. VOID ADAPTIVE PRECISION** | Q4 / Q8 / MXFP4 / MXFP8 / BF16 per tensor by measured sensitivity | real activations | per-tensor error sweep + end-to-end token / logit test | PackStore format field (q8 / q4 exist) | Q8 + split done; per-tensor next |

## 5. Ranked directions for Kimi on VOID (impact from measured inputs, ARCH)

| rank | direction | expected effect on bytes or time per token | cost | risk | needs |
|---|---|---|---|---|---|
| 1 | **S19 non-blocking expert fetch overlapped with the dense stream** | removes the serial wait: 71–87 s → toward max(I/O, compute) = 42–59 s per token at the container disk rates (cost model) | low | low (exact) | software |
| 2 | **Multi-token verification + drafter (A + D)** | 1.6× (AL 2, w = 2) to 2.5× (AL 4.6) fewer bytes per token; loss if AL ≈ 1 | medium-high (drafter port + verify path) | medium (AL on CPU-feasible prompts unknown) | software; drafter weights |
| 3 | dense residency (R1, done) + per-tensor Q4 (E) | −18 % (done, 14 GiB) ; Q4 on tolerant tensors further | medium | quality (must pass end-to-end) | software |
| 4 | demand-first idle-bandwidth expert prefetch (B) | PUB +21 % on a laptop; VOID recall 46–49 % | low after S19 | low (transfer-only) | software |
| 5 | expert packs + O_DIRECT direct-to-buffer reads | removes copies / page-cache double buffering; container PackStore load ran at 0.32 GB/s vs device 1.4–2.0 GB/s | low-medium | low | software |
| 6 | layer-pinned expert cache | −10–15 % of expert bytes at 12–16 GB | low | low | software |
| 7 | prefill path (T > 1 kernel efficiency) | TTFT; also the verify pass of rank 2 | medium | low | software, later RTL |
| 8 | VOID engine: QMV over T rows, union-fetch DMA, NDP near SSD | hardware lever beyond the CPU laptop | high | high | RTL → FPGA |

Directions needing a new helper model: 2 (drafter), 4 (only if the 0-parameter predictor is not enough). Directions
needing RTL changes: 8 (and 2 / 7 for engine-level verify throughput: QMV with several activation rows reuses each
weight word for T rows — the engine already supports T-row QMV in VZX-H; to be checked against Kimi shapes).

## 6. Can the 24 GB laptop reach GPU speed on Kimi? (ARCH, stated with numbers)

* GB300 reference (PUB): 9.35 ms per token at batch 1 (≈ 107 tok/s); with DSpark ≈ 3× faster.
* Laptop after the measured / modelled VOID levers: ≈ 30–69 GB of reads per token. At 2–7 GB/s of external-SSD read
  bandwidth (to be MEASURED on the laptop; container disk 1.4–2.0 GB/s): **4–35 s per token**, i.e. 0.03–0.25 tok/s —
  roughly 400–4,000× slower than the GB300 batch-1 reference. The gap is storage bandwidth: the GB300 node holds all
  weights in HBM (several TB/s per GPU; vendor figure not verified here) and never reads storage per token.
* Consequence (honest): GPU-parity on Kimi K3.1 Pro is **not reachable** on a 24 GB laptop with an external SSD by any
  software technique found; the levers above improve the laptop several-fold, not a thousand-fold. Parity needs the
  weights in high-bandwidth memory close to compute — i.e. the VOID hardware line (engines with HBM / large SRAM,
  near-data compute, multi-engine EP), measured on FPGA then ASIC. The laptop target stays a *capability* target
  (runs at all, correct, within 24 GB), not a speed-parity target.

## 7. Mapping: technique → existing VOID units

| technique | software unit (today) | hardware unit (today) | change |
|---|---|---|---|
| non-blocking expert fetch / overlap | `tools/vz_kimi_real.py ffn`, `vz_kimi_hub.py` thread pools; `src/vz_llm.c` I/O ring | DMA (multi-outstanding, 256-bit), engine2 sequencer | software now; DMA queueing already in RTL |
| multi-token verify | `KimiReal.forward(T>1)`, `vz_matmul` T rows | QMV / QMX T-row path, ATTD | verify scheduler (new); engine reuse of weight words for T rows |
| drafter | (new) `tools/vz_kimi_draft.py` | QMV / VPU | new model port |
| expert predictor | `tools/vz_kimi_route_predict.py` (measured) | MoE top-k unit | I/O scheduler hook |
| routing intelligence | `vz_kimi_expert_cache_sim.py`, `vz_kimi_specverify_model.py` | MoE router / dispatcher | analysis only |
| adaptive precision | `vz_kimi_pack.py` (Q8 / Q4 + split), PackStore | QMV Q4 / Q8 / MXFP4 / BF16 planes | per-tensor selection |
| residency | `plan_residency` (done) | memory controller / SRAM | — |
| expert packs | PackStore (dense) | DMA | expert record format (new file type, no change to VZM / VZX / VZX-H) |

## Sources

DSpark: https://arxiv.org/abs/2607.05147 · DeepInfer-Mac: https://arxiv.org/abs/2610.36564 · SpecPrefetch:
https://arxiv.org/abs/2607.24787 · Prefetch-Steered Routing: https://arxiv.org/abs/2610.34721 · SPICE:
https://arxiv.org/abs/2608.21240 · FlashMoE: https://arxiv.org/abs/2601.17063 · SSD energy: https://arxiv.org/abs/2508.06978
· SP-MoE: https://arxiv.org/abs/2510.10302 · MoE-SpeQ: https://arxiv.org/abs/2511.14102 · vLLM Kimi K3.1 Pro:
https://vllm.ai/blog/2026-11-04-kimi-k31-pro · vLLM speculative decoding (Inferact / Red Hat):
https://vllm.ai/blog/2026-12-01-inferact-redhat-speculative-decoding · vLLM Kimi K3 optimizations:
https://vllm.ai/blog/2026-09-13-kimi-k3-performance-optimization · vLLM recipe: https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro
· KTransformers (SOSP '25): https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/
· SGLang SSD expert pack: https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/ · flash-moe: https://github.com/fiveangle/flash-moe
· Nebius Vera Rubin: https://nebius.com/blog/posts/nebius-achieves-nvidia-vera-rubin · Artificial Analysis:
https://artificialanalysis.ai/models/kimi-k3-1-pro · Lightseek TokenSpeed: https://lightseek.org/blog/tokenspeed-kimi-k3-1.html
