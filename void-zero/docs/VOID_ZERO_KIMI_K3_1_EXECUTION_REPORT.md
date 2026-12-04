# VOID ZERO — Kimi K3.1 Execution Report

**Status: 2026-12-04 22:00 UTC; updated in the pre-hardware phase (2026-12-05 UTC) with MXFP4 / BF16 on the QMV path
and the real KDA core, SiTU, AttnRes and MXFP4 experts on the engine HDL (§9, §11, §15–§20).** Nothing below is projected.

**Labels used:**
- **MEASURED-CPU**: run on this machine's CPU.
- **HDL-SIM**: Verilator simulation of the RTL; cycles only, no frequency.
- **FORMAL**: yosys proof.
- **ARCH**: a count derived from measured data, with no time or cycles.
- **SYNTH-EST**: synthesis estimate.
- **FPGA / ASIC**: none was run, so none is claimed.

No tokens/s, frequency, power or GPU claims are made.

---

## 1. Branch / commit
- Branch `claude/void-zero-memory-computing-qcfhzy`.
- Kimi commits:
  - `504ea5c`…`fe6e8b1`: loader, tokenizer, executor, reference, tests, HDL replay tools.
  - `8bc53ff`, `efeb9d1`, `ce0c299`: whole-model generation results.
  - `c74bc49`: QMVD measurement.
  - `5c656d1`: EP analysis.
- History preserved. VZM / VZX / VZX-H are unchanged. The Qwen / OLMoE / OLMo paths are untouched.

## 2. Checkpoint location
- Source: `moonshotai/Kimi-K3.1-Pro`, pinned at revision `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`, on huggingface.co.
- Size: 96 safetensors shards, **1,561,217,377,280 bytes (1.56 TB)**.
- This machine has about 2–4 GB of free disk, so the checkpoint is **not stored**. Tensors are read on demand by HTTP range
  requests (`tools/vz_kimi_hub.py`):
  - offsets come from the 96 shard headers (`/home/user/models/kimi_meta/hdr/`);
  - each read is checked for HTTP 206 and the exact byte length;
  - the SHA-256 of every tensor read is recorded (`results/kimi_k31/gen_paris.sha256.json.gz`).
- No substitute model was used and no weights were generated.

## 3. Architecture (from the real config.json, shard headers and the reference model source; not assumed)
Text decoder `KimiLinearForCausalLM`:
- **93 layers:** 69 KDA (Kimi Delta Attention, linear) + 24 MLA/DSA. The full-attention layers are 0-based l = 3, 7, 11, …
- **Sizes:** hidden 7168, vocabulary 163,840, RMSNorm eps 1e-5.
- **KDA:**
  - 96 heads × 128.
  - Short convolution: kernel 4 on q / k / v, then SiLU.
  - Full-rank forget gate f_a [128, 7168] → f_b [12288, 128], gate lower bound −5, A_log (first 96 used), dt_bias.
  - β = sigmoid(b_proj).
  - Delta-rule recurrent state of 128 × 128 per head.
  - Output gate g_proj [12288, 7168]; o_norm.
- **MLA:**
  - q_lora 1536, kv_lora 512; per head 128 NoPE + 64 rope-part dimensions, with **no rotary embedding** (`mla_use_nope`).
  - v_head 128; scale 192^-0.5; output gate.
- **DSA indexer:**
  - 32 heads × 128; weights_proj; k_norm (LayerNorm with bias); top-k 2048.
  - While the context has ≤ 2048 positions, every cached position is selected.
- **MoE (layers 1–92):**
  - 896 experts, top-16; sigmoid + e_score_correction_bias (noaux_tc); renormalised.
  - **Latent experts:**
    - down-projection 7168 → 3584;
    - per expert, w1 / w3 [3072, 3584] and w2 [3584, 3072] in **MXFP4** (E2M1 nibbles, E8M0 scale per 32);
    - weighted sum, RMSNorm, then up-projection 3584 → 7168.
  - Plus 2 shared experts (6144 intermediate) on the full x.
- **Layer 0:** dense MLP, 33,792 intermediate.
- **Activation situ(g, u)** = 4·tanh(g/4)·σ(g) · 25·tanh(u/25).
- **AttnRes:** residual mixing over 8 blocks of 12 layers, plus an output AttnRes.
- **Head:** final norm; untied LM head [163840, 7168].
- **Tokenizer:** tiktoken BPE (`tiktoken.model`, SHA-256 b6c497a7…), 256 reserved special tokens, BOS 163584, EOS 163585.
  - It was rebuilt from the checkpoint's data files.
  - The checkpoint's Python tokenizer code was **not executed**: remote code was refused.

## 4. File inventory (`results/kimi_k31/model_inventory.json`, MEASURED from the headers)
497,340 tensors in total.

| Category | GB | dtype |
|---|---|---|
| Routed experts (494,592 tensors) | 1,446.456 | U8 (MXFP4 + E8M0) |
| Attention (KDA / MLA+DSA) | 72.761 | BF16 + F32 |
| Shared experts | 24.310 | BF16 |
| Router + latent projections | 10.637 | BF16 + F32 |
| LM head | 2.349 | BF16 |
| Token embedding | 2.349 | BF16 |
| Dense MLP (layer 0) | 1.453 | BF16 |
| Vision tower (not used by the text decoder) | 0.895 | — |

- One routed expert is 17,547,264 bytes.
- `tests/test_kimi_real.py` checks:
  - the header byte sizes add up to the index's `total_size` exactly;
  - every decoder tensor the executor needs exists with the expected shape;
  - there are 92 × 896 × 6 expert tensors.

## 5. Weight loading (MEASURED-CPU)
- **Streaming reader:** 16 parallel range requests in 32 MB chunks, prefetching the next layer while the current one
  computes.
- **Whole generation run:** **497.6 GB** read in 63,477 requests, 134.8 MB/s on average.
- **Byte check:** the reader's bytes match a previously downloaded tensor slice byte for byte (opt-in test).
- **Precision:** BF16 matrices are kept as BF16 and widened to fp32 in row blocks. MXFP4 experts are repacked into VOID's
  MXFP4 tensor format and multiplied with the VOID C kernel.
- **Caveat:** a successful load is not counted as a successful run. Sections 6–8 show the runs.

## 6. CPU execution (MEASURED-CPU)
- **Executor:** `tools/vz_kimi_real.py`, using the VOID C kernels and the VOID MXFP4 matrix multiply. All operators are
  implemented as in the real model: KDA, MLA/DSA, latent MoE, situ, AttnRes.
- **Independent reference:** `tools/vz_kimi_ref.py`, written separately in float64 with torch:
  - its own BF16 and MXFP4 decoding;
  - explicit convolution;
  - explicit delta rule;
  - non-absorbed MLA with a causal mask;
  - its own top-k routing.

## 7. Layer verification (MEASURED-CPU, real weights, real prompt with BOS, 6 tokens)

| Layer | Kind | max rel (attn in / attn out / ffn in / ffn out) | Routing |
|---|---|---|---|
| 0 | KDA + dense MLP | 5.7e-8 / 1.4e-7 / 6.2e-7 / 1.7e-7 | — |
| 1 | KDA + MoE | 1.7e-7 / 1.3e-7 / 7.1e-8 / 1.4e-7 | identical |
| 2 | KDA + MoE | 3.5e-7 / 4.1e-7 / 2.0e-7 / 2.0e-7 | identical |
| 3 | MLA/DSA + MoE | 4.5e-7 / 7.6e-7 / 4.2e-7 / 1.9e-7 | identical |

- Acceptance criterion: rel < 1e-5. All four layers pass by more than an order of magnitude.
- Source: `results/kimi_k31/layer_check_4_first_run.json`.

## 8. Whole model (MEASURED-CPU) — all 93 layers, real weights
Prompt "The capital of France is" with BOS (ids [163584, 1008, 10484, 318, 15383, 387]); greedy decoding of 3 tokens.

| Forward | Tokens | Dense weights read | Experts (distinct) / bytes | Wall | Next token | Top alternatives |
|---|---|---|---|---|---|---|
| Prefill | 6 | 109.2 GB | 6,346 / 111.4 GB | 2,574 s | **" Paris"** (17.05) | " a" 15.66, " one" 15.36, " the" 14.69 |
| Decode 1 | 1 | 109.2 GB | 1,472 / 25.8 GB | 947 s | **"."** | ",", ".\n" |
| Decode 2 | 1 | 109.2 GB | 1,472 / 25.8 GB | 849 s | **" Paris"** | " It", " The", " (" |

- **Output:** "The capital of France is Paris. Paris".
- **Numerics:** all logits finite in every layer; peak RSS 7.0 GB.
- **State carry:** decoding reuses the carried state (KDA convolution and recurrent state, MLA latent cache, DSA index-key
  cache).
- **Timing:** wall time is dominated by streaming weights over the network. It is **not** a performance figure.
- **Files:** `results/kimi_k31/gen_paris.{json,log,sha256.json.gz}`.
- **Whole-model state-carry check (done):** `prefill_paris.json` runs one forward over all 8 tokens of "The capital of
  France is Paris." and records the logits at every position. It took 2,591 s, with peak RSS 7.2 GB.
  `results/kimi_k31/state_carry_check.json` compares it with the step-by-step generation:

| Decode step | Position in the single pass | Top-10 tokens | Max relative difference in top-10 logits |
|---|---|---|---|
| 0 (" Paris") | 5 | identical | 2.1e-7 |
| 1 (".") | 6 | identical | 3.5e-7 |
| 2 (" Paris") | 7 | identical | 4.0e-7 |

## 9. HDL-SIM (rtl/vz_engine2.sv, the existing engine; no new engine)
What maps to the RTL, and its status:

| Kimi part | Engine instruction | Status |
|---|---|---|
| MoE routing (896 experts, top-16, sigmoid + bias, renormalise) | ROUTE (vz_moe) | **DONE, PASS**: real router logits from all 92 MoE layers × 8 positions = **736 routes** in 46 simulations. Memory bit-exact vs the device model; expert ids identical to the CPU path in 736 / 736 (set and order) and to float64 in 736 / 736; weights within 1.2e-7. 2,844,042 cycles (`results/kimi_k31/prefill_paris_hdl_route.json`). |
| MLA attention core (24 layers, 96 heads, D 192, V zero-padded) | ATTD (vz_attn2) | **DONE, PASS**: real q / K / V from all **24 MLA layers** × 8 positions × 96 heads = **18,432 ATTD**. Memory bit-exact vs the device model; padding columns exactly 0; max relative error 4.6e-7 vs float64 and 2.5e-6 vs the CPU path. 5,041,224 cycles, 210,051 per layer (`results/kimi_k31/prefill_paris_hdl_mla.json`). |
| Latent MoE experts, MXFP4 | QMVD flags bit 1 (engine build QMX = 1: `vz_tile` OP_QMVX, `vz_epi_lane` mx mode, `vz_mx_lane` per lane) | **DONE, PASS** (pre-hardware phase): 2 REAL experts of layer 1 (ids 295, 809; checkpoint MXFP4 bytes, no requantisation), 8 real latent activations each: QMVD w1, QMVD w3 (x reused), SiTU on the VPU, QMVD w2. Bit-exact vs the device model; **0.50 % / 0.44 %** vs float64 — the engine quantises activations to int8 per 64-group (the CPU MXFP4 kernel keeps fp32 x: 2.3e-7 / 5.2e-7). 9,505,035 cycles per expert for 8 tokens (`results/kimi_k31/capture_paris_hdl_layer.json`, `tests/test_rtl_qmv_mx.py`). |
| BF16 dense projections | 4 × QMVD (Q4 planes) + 3 ADD + SCALE — no new RTL | **DONE on random BF16 at Kimi K = 7168** (`tests/test_rtl_qmv_bf16.py`): block-aligned int16 per (row, 64-group) as four Q4 planes; bit-exact vs model; 0.35 % vs float64 (int8 activations); **2.55×** the cycles of one Q4 QMVD. Real Kimi projection matrices were **not** run on HDL. |
| KDA short conv + SiLU, q/k L2 norm, gate, beta, gated delta rule, gated RMSNorm | VPUD programs (MUL, ADD, SILU, SUMSQ, ADDS, RSQRT, SCALE, EXP, SIGMOID, AXPY, VM) — existing microcode ops | **DONE, PASS** on the REAL layer-0 data (8 tokens), the stages CHAINED on HDL outputs: end to end **3.7e-7 vs float64** (CPU path 4.4e-7), 1.5e-7 vs CPU; 17,031,600 cycles (delta rule 96 heads: 14,286,624). Projections (BF16) are inputs here. |
| SiTU activation | VPUD: b·tanh(g/b) = 2b·σ(2g/b) − b, composed | **DONE, PASS with a stated accuracy limit**: 270,336 real elements (layer-0 dense FFN) **8.1e-6 vs float64** (CPU tanhf 1.4e-7; max abs error 7.4e-7) — cancellation of 2σ−1 near 0; a dedicated tanh microcode op would remove it (not built). |
| AttnRes (block attention residual) | VPUD (ADD, DOT, SUMSQ, RSQRT, MAX, SUBS, EXP, SUM, RECIP, AXPY, MUL) | **DONE, PASS**: the 4 real AttnRes calls of layers 0–1 (d 7168, 1–2 sources), ≤ 3.5e-7 vs CPU and ≤ 3.2e-7 vs float64. |
| DSA indexer (scores + top-k) | — | **NOT RUN on HDL**: at ≤ 2048 positions it selects every position (checked from the capture), so dense ATTD is the exact result; longer contexts were not run. |

**Whole-model HDL execution of Kimi has still not been done.** Every operation class of a Kimi layer has now run on
the engine RTL with real Kimi data (routing all 92 MoE layers, attention all 24 MLA layers, the KDA core of layer 0,
SiTU, AttnRes, 2 real MXFP4 experts; BF16 on random data at Kimi K). The whole chain (93 layers, ~1,500 experts per
token, BF16 projections) was not simulated: at the measured cycle counts it is ~10^10 cycles per token.

Capture of the layer-0/1 data: `tools/vz_kimi_capture.py` (real weights, the recorded prompt ids; the instrumented
KDA equals `KimiReal.kda` bit for bit). Replay: `tools/vz_kimi_hdl_layer.py`. A first replay run was interrupted:
the testbench loads / dumps the whole 1 M-word memory through the host port one word per cycle, so a program took
minutes; the harness now loads / dumps only the words in use and runs one KDA head per program (log kept as
`capture_paris_hdl_layer_run1_INTERRUPTED_slow_harness.log`; its two completed stages gave identical numbers).

Harness problems found and fixed during this work (the engine was not at fault in either case):
- **Route replay, first run:** 64 routes were packed per simulation, so operand addresses went past 65,535 and overflowed
  the 16-bit instruction fields. The engine and the device model ran the same corrupted program, so memory still matched,
  but 0 of 736 ids matched. The harness now packs 16 routes per simulation and asserts the bound. The bad result is kept
  as `prefill_paris_hdl_route_BADHARNESS_addr_overflow.json`.
- **MLA replay:** the memory layout was sized for fewer than 8 positions, and the default 512-instruction program memory
  was too small for 769 instructions. The replay now uses a packed layout and the engine's existing IAW = 10 build
  parameter. No RTL was changed.

## 10. Multi-engine (ARCH, from the MEASURED routing of §8; `results/kimi_k31/ep_analysis.json`)

| Engines | Expert bytes, busiest engine per decode token | Speed-up vs 1 engine (ideal) | Imbalance mean / max | Mesh traffic per token (fp32 / int8 x) |
|---|---|---|---|---|
| 1 | 25.83 GB | 1× | 1.00 / 1.00 | 0 |
| 3 (round-robin) | 11.98 GB | 2.16× (3×) | 1.39 / 2.06 | 7.9 MB / 5.0 MB |
| 7 (round-robin) | 7.12 GB | 3.63× (7×) | 1.93 / 3.06 | 16.9 MB / 10.7 MB |

- **Why scaling is limited:** with static placement, load imbalance from the 16-of-896 routing limits scaling. Contiguous
  placement gives the same result to within 2%.
- **Traffic is small:** mesh traffic is about 0.1% of the expert bytes.
- **No Kimi multi-engine run:** the multi-engine RTL (3 and 7 engines over the VC mesh, Phase R) runs OLMoE / Qwen /
  OLMo, not Kimi, because the experts need MXFP4 QMV (§9).
- **Not claimed:** weight-partitioned EP for Kimi.

### Shared-x quantisation (§7 of the mission) — measured before deciding
Source: `results/a_items/shared_xq_measure.json`, HDL-SIM, every run bit-exact against the device model.

- **Cost model:** one QMVD costs q(K) + 33 + r(K)·M cycles **exactly**.
  - K 1024: q = 2,115, r = 36.
  - K 2048: q = 4,227, r = 71.
  - q is about 2.06 cycles per element and is independent of M.
- **What sharing x would save:** across NE engines, sharing x removes (NE−1)·q engine-cycles:
  - 8,454 at 3 engines (K 2048);
  - 25,362 at 7 engines (K 2048).
- **Why it was not implemented:** the engines quantise at the same time, so latency does not change. The saving is in
  engine work and energy only. The existing `reuse` flag already skips re-quantisation within one engine.
- **Where a latency gain would come from:** overlapping quantisation with weight streaming inside `vz_qmv`. That is a
  separate change and was not made.

## 11. Formal (FORMAL)
- **MXFP4 change (pre-hardware phase):** `vz_qmv_unit` gained assertions that flags bit 1 reaches the tile only in an
  MXF build; MXF 0 / 1 × (OUTS 4 MW 1 WDW 256, OUTS 2, OUTS 4 MW 8 WDW 512): **6 / 6 PROVEN** (k-induction;
  `rtl/formal/run_formal_mxf.sh`). One run was OOM-killed by a concurrent job (kept as `_OOMKILLED`) and re-run alone:
  PROVEN. The MXFP4 lane datapath itself was proven earlier (64 / 64 positions).
- The tile epilogue mx mode (`vz_epi_lane`) is verified by bit-exact simulation, not formally.
- **QMV unit, OUTS 8 / MW 8 / WDW 512** (the FPGA board configuration), Phase R re-run with a 3-hour limit:
  - base cases k = 1 and k = 2 proven;
  - induction step unfinished → **TIMEOUT, not counted**.
  - This is a stated gap for the board build.
- All earlier proofs stand (`docs/REPORT_FORMAL_VERIFICATION.md`).

## 12. Synthesis
- Generic (vendor-free) synthesis of the engine with QMX 0 / 1: `asic/scripts/synth_generic.ys`
  (see `docs/VOID_ZERO_FINAL_PRE_HARDWARE_COMPLETION_REPORT.md` for the outcome). SYNTH-EST only.
- No FPGA or ASIC run, and no frequency claim.

## 13. RAM (MEASURED)
- Machine: 16 GB, 4 CPUs.
- Kimi whole-model run: peak RSS **7.0 GB**.
- Peak RSS for the layer 0–3 check: 5.9 GB.
- Streaming per layer bounds memory to roughly one layer's dense weights, its selected experts, and the prefetch of the next
  layer.
- **Incident:** running Kimi at the same time as the regression caused one OOM kill of `test_full_model_engine` (§17).

## 14. Disk (MEASURED)
- Free disk is 2–4 GB, against a 1.56 TB checkpoint.
- Kimi needs **0 bytes** of checkpoint on disk: only 96 headers (about 100 MB) plus tokenizer files are stored.
- Results: about 3 MB per run, plus npz captures.

## 15. Cycles (HDL-SIM)
- **QMVD decomposition:** §10.
- **Kimi ROUTE:** 2,844,042 cycles for 736 routes, about 3,864 per route including program overhead.
- **Kimi MLA ATTD:** 5,041,224 cycles for 18,432 head-queries (24 layers × 210,051).
- **Kimi KDA core, layer 0, 8 tokens:** 17,031,600 (conv 1,512,451; l2norm 317,958; gate 391,425; delta rule
  14,286,624 = 148,819 per head; gated RMSNorm 523,142).
- **SiTU (270,336 elements):** 3,008,431. **AttnRes:** 117,155 – 193,851 per call.
- **One real MXFP4 expert, 8 tokens (w1 + w3 + SiTU + w2):** 9,505,035.
- No cycle figure is converted to time.

## 16. Accuracy
- **Per layer:** layers 0–3 vs the independent float64 reference, ≤ 7.6e-7 relative, routing identical (§7).
- **Whole model:**
  - output is coherent and correct ("Paris"), with " Paris" at +1.39 logits over the next candidate;
  - all logits finite;
  - a single pass over the whole text reproduces all 3 decode steps: top-10 identical, relative difference ≤ 4.0e-7 (§8).
- **On the HDL engine:** routing is identical in 736 / 736 routes; MLA attention is within 4.6e-7 of float64; the KDA
  core 3.7e-7; AttnRes ≤ 3.2e-7; SiTU 8.1e-6 (composed tanh); MXFP4 experts 0.44–0.50 % (int8 activations) (§9).
- **Limitation:** no reference for the whole model. An official implementation of a 1.56 TB model cannot run on this
  machine (vLLM needs GPUs, and the transformers port needs the full checkpoint in memory). Whole-model logits are
  therefore **not** compared against an official reference, and are not claimed to be.

## 17. Failed tests
- **`test_vzx2h2_q8pair`:** a genuine test bug. It called `_q8_as_q4(None, …)` after that method began reading
  `self.q8_layout`. The test was fixed without changing any assertion; 2 of 2 now pass.
- **`void_dense` and `void_kv`:** the suites crashed from disk exhaustion / OOM caused by other concurrent jobs. Re-run in
  isolation: 6 of 6 and 5 of 5 pass. The original FAILs are kept in the record.
- **`test_full_model_engine`, final-head re-run:** FAIL (0 of 1). The kernel OOM-killed the test process (5.7 GB RSS) while
  the Kimi run was going. The same suite passed 4 of 4 in the full 53-suite regression. It will be re-run in isolation.
- **Formal, QMV OUTS 8:** TIMEOUT (§11).
- **`test_full_model_engine`, "isolated" re-run 1:** FAIL again — OOM-killed because other jobs (Kimi capture, HDL
  replay, BF16 test, formal) ran at the same time; in addition, `/dev/shm` still held 8.6 GB of engine images from the
  two killed runs. Leak fixed (`_remove_stale_images`); the suite is part of the final regression
  (`results/regression_2026-12-05_final/`).

## 18. Limitations
- **Wall time:** prefill took 43 minutes and decoding 14–16 minutes per token. This is network streaming at
  about 135 MB/s and is not a speed result.
- **Precision:** VOID computes in fp32 throughout. vLLM rounds the AttnRes prefix to BF16; VOID keeps fp32. This is an
  intentional, documented difference.
- **Context length:** tested only up to 8 positions. DSA top-k selection only becomes active beyond 2048 positions, and has
  **not** been exercised.
- **Batch:** 1.
- **Vision tower:** not used.

## 19. Blockers
1. ~~D2: MXFP4 in the engine's QMV~~ — done (the directive asked for it); real experts run on HDL.
2. ~~RTL for KDA, situ, AttnRes, BF16~~ — run as engine programs on existing ops (no new RTL); the DSA indexer for
   > 2048 positions and a whole-model HDL run remain.
3. **No local storage for 1.56 TB:** each forward re-streams about 112 GB of dense weights.
4. **No GPU or other hardware**, so there is no official whole-model reference.

## 20. Exact next step
1. Final regression (running) and the final pre-hardware report.
2. With the laptop + SSD: mirror the checkpoint (`VZ_KIMI_CACHE=... tools/vz_kimi_hub.py mirror`), then run long
   contexts (> 2048, DSA top-k active) and replay the indexer on HDL.
