# VOID ZERO — FINAL PRE-HARDWARE COMPLETION REPORT

Branch `claude/void-zero-memory-computing-qcfhzy`, final state and last commits: `VOID_ZERO_MASTER_PROGRESS.md` (generated from the
repository at that commit). Date 2026-12-05.

**Labels.** Every number carries one: **CPU** (measured on this 4-core / 16 GB container), **ARCH-SIM** (architecture
simulator), **HDL-SIM** (Verilator simulation of the RTL: cycles only, no clock, no frequency), **FORMAL** (SymbiYosys /
yosys-smtbmc proof), **SYNTH-EST** (Yosys generic or UltraScale+-family mapping: cell counts only). There is **no FPGA
and no ASIC result**, and no tokens/s, frequency, power or NVIDIA comparison is claimed for VOID hardware.

---

## 1. What is done

| Area | Done in this project (cumulative) | This phase |
|---|---|---|
| Software | VOID LANG → `voidc` → VZX; CPU runtime (C kernels), Q4 / Q8 / AWQ / GPTQ / MXFP4; streaming, residency, prefetch, paged KV; external-SSD software; loader fuzzing | Kimi external-SSD mirror (resume, free-space guard, exact size + hub SHA-256, local reads first, no re-download) |
| Models on CPU | Qwen2.5-0.5B, OLMoE-1B-7B, OLMo-1B; **Kimi K3.1 whole model, real streamed weights**: 'The capital of France is' → ' Paris' '.' ' Paris' (497.6 GB streamed, peak RSS 7.0 GB; 2,574 s first token, 849–947 s per decode token — CPU) | capture of real layer intermediates for HDL replay |
| Architecture | VZX-H v2 ISA, VZX → VZX-H translator, engine2 (sequencer, SIMD VPU, QMV, ATTD, MoE route/dispatch, DMA), VC mesh, multi-engine with EP | **MXFP4 in the QMV RTL** (`QMX`), **BF16 as four Q4 planes** (no new RTL) |
| RTL (HDL-SIM) | Qwen2.5-0.5B, OLMoE-1B-7B, OLMo-1B whole models on engine2 (tokens identical to the C runtime); Qwen on 3 engines | **Kimi KDA core, SiTU, AttnRes and real MXFP4 experts on engine2**, every program bit-exact vs model |
| Formal | sequencer, VPU control, DMA (mo, 64/256-bit), QMV unit, lanes (Q4/Q8/MX per element), MoE top-k, mesh routers, node agent, host bridge | QMV unit MXF 0 / 1: 6 / 6 PROVEN |
| FPGA prep | AXI board wrapper, register map v3, driver architecture, xdc / Vivado / Quartus templates, Yosys SYNTH-EST | `QMX` generic in the Vivado template |
| ASIC prep | readiness review | `asic/`: SDC template, generic synthesis script, step table (what needs a PDK / SRAM compiler / tools) |

## 2. What works end to end

**The one connected path** (VOID Language → voidc → VZX → `vz_vzx2h2` → VZX-H v2 → `rtl/vz_engine2.sv` → multi-engine
`rtl/vz_multi_engine2.sv`) runs whole models unmodified, HDL-SIM:

| Model | Path | Result |
|---|---|---|
| Qwen2.5-0.5B (24 layers) | single engine | tokens [16, 15, 15] = C runtime = C LLM forward |
| Qwen2.5-0.5B | 3 engines over the VC mesh | next token 14623 = C runtime; logits bit-exact vs single-engine model; 2.52× fewer cycles per position than one default engine (HDL-SIM, 84 % efficiency) |
| OLMoE-1B-7B (16 layers, MoE) | single engine | tokens [313, 187] = C runtime |
| OLMo-1B (16 layers) | single engine | tokens [426, 13, 426] = C runtime |
| OLMoE layer 3, real routing | 3 / 7 engines, expert parallel | 2.656× / 5.06× (HDL-SIM cycles) |

**Kimi K3.1** runs end to end **on CPU** (whole model, real weights). On the **engine RTL**, every op class has run with
**real Kimi data**, but not chained into one whole-model run (§4).

## 3. What is formally proven (FORMAL)

| Unit | Result |
|---|---|
| engine2 sequencer (sub-units abstracted) | PROVEN |
| SIMD VPU control (FP 0 / FP 1) | PROVEN |
| DMA `vz_dma_mo` (OUTS 4), `vz_dma_w` (64- and 256-bit) | PROVEN |
| QMV unit control / AXI / memory port: OUTS 2 / 4, MW 1 / 8, **MXF 0 / 1** | PROVEN (9 configurations) |
| QMV unit OUTS 8 (board configuration) | **TIMEOUT** (10,800 s; base cases only) — not counted |
| Q4 / Q8 / MXFP4 lanes (each of 64 element positions) | 64 / 64 PROVEN each (compositional) |
| MoE streaming top-k queue | PROVEN |
| Mesh router (VC; all 3×3 positions), bounded wait | PROVEN |
| Node agent, AXI-Lite mesh host bridge (multi-engine) | PROVEN |
| Streaming EP dispatch queue `vz_ep_dispatch` (credits, FIFO bounds, completion; 3 mutants caught) | PROVEN (tag ordering: simulation only) |
| Mesh deadlock freedom (structural channel-dependency graph, 2×2 … 16×16) | acyclic (tool-checked argument, not a machine proof of the RTL) |
| Whole-mesh delivery bound | **TIMEOUT / BLOCKED** by solver (bounded depths only) |
| Attention (`vz_attn2`), fp32 datapath, epilogue, tile, whole multi-engine | **NOT RUN** — simulation only |
| Sequencer of the memory system beyond DMA (ECC etc.) | NOT RUN (ECC not designed) |

Details: `docs/REPORT_FORMAL_VERIFICATION.md`.

## 4. What is simulation-only (HDL-SIM / ARCH-SIM)

* All engine datapaths (fp32 add / mul / exp / rsqrt, QMV arithmetic, attention, epilogue): bit-exact against the
  device model and checked against float64 references — simulation, not proof.
* Kimi on HDL with real data (this phase, `results/kimi_k31/capture_paris_hdl_layer.json`, all programs bit-exact vs model):

| Kimi stage (layer 0 unless stated) | Cycles (HDL-SIM) | Accuracy |
|---|---|---|
| short conv + SiLU | 1,512,451 | 1.1e-7 vs float64 |
| L2 norm q / k | 317,958 | ≤ 1.8e-7 |
| gate (lower bound −5) / beta | 391,425 | ≤ 1.8e-7 |
| gated delta rule, 96 heads | 14,286,624 | 6.0e-7 vs float64 |
| gated RMSNorm | 523,142 | 1.2e-7 |
| **KDA core end to end** | **17,031,600** | **3.65e-7 vs float64** (CPU kernel 4.4e-7) |
| SiTU (dense FFN, 270,336 elements) | 3,008,431 | 8.1e-6 vs float64 — **stated limit** (tanh composed from sigmoid; CPU 1.4e-7) |
| AttnRes, 4 real calls | 117k–194k each | ≤ 3.5e-7 |
| 2 real MXFP4 experts (w1, w3, SiTU, w2) | 9,505,035 each | 0.50 % / 0.44 % vs float64 (int8 activations) |
| routing, 92 layers × 8 positions | — | 736 / 736 ids identical |
| MLA attention, 24 layers | — | bit-exact vs model, ≤ 4.6e-7 vs float64 |
| BF16 QMV (4 Q4 planes), M 64 K 7168 | 78,053 (2.55× one Q4 QMVD) | 0.35 % vs float64 (random BF16, not real Kimi matrices) |

* Multi-engine scaling, expert-parallel placement, shared-x quantisation decision: HDL-SIM / ARCH-SIM.
* SYNTH-EST resource counts (§7, §8) are tool estimates, not hardware.

## 5. Not done (development), stated

| Item | Why |
|---|---|
| Kimi whole-model HDL simulation (93 layers, one token) | ≈ 10^10+ cycles; every op class was run instead |
| Kimi on the multi-engine RTL | placement analysed at ARCH level only |
| Kimi BF16 projections with **real** matrices on HDL | BF16 path verified on random BF16 at Kimi K |
| Kimi long context > 2048 (DSA indexer actually selecting) | ≈ 15 min per decode token on CPU with network streaming; needs the SSD mirror |
| Dedicated tanh / SiTU op | composed form has 8.1e-6 relative error |
| ECC / parity on memories and links | not designed |
| Formal: attention / fp32 datapath; QMV OUTS 8 induction; whole-mesh bound | TIMEOUT / not run |

## 6. Final tests

**Final full regression** (`tools/run_tests.py`, every suite, started at commit 3d8fc94, run without competing jobs;
`results/regression_2026-12-05_final/`):

| Suites | PASS | FAIL | SKIPPED |
|---|---|---|---|
| **60** | **368** | **0** | **2** |

* Model suites: Qwen / OLMo / OLMoE on CPU (`test_void_model`, `test_void_dense`, `test_void_moe`) PASS; whole models on
  the engine RTL `test_full_model_engine` **4 / 4 PASS (8,966 s)** — the suite that was OOM-killed in the previous
  phase; multi-engine `test_multi_engine_e2e` 4 / 4 (2,625 s), `test_multi_engine_full_model` 1 / 1 (2,210 s); Kimi
  `test_kimi_adapter` 9, `test_kimi_ops` 7, `test_kimi_hub_cache` 5, `test_kimi_real` 3 PASS; all RTL suites
  (`test_rtl_*`, incl. `test_rtl_qmv_mx` 4 and `test_rtl_qmv_bf16` 3) PASS.
* **2 skips explained:** `test_kimi_real` network tests, opt-in with `VZ_KIMI_NET=1` (they stream real Kimi weights from
  huggingface.co); the same weights ran in the recorded whole-model CPU run.
* **No OOM / ENOSPC failure** in this run, so no isolated re-run was needed; the earlier OOM failure is listed in §10.
* Result files rewritten by the suites (timings only) are kept in `regenerated_by_regression/`; originals restored.
* Commits after 3d8fc94 touch docs, templates and ASIC scripts only; the affected suites (`test_fpga_flow`,
  `test_kimi_hub_cache`) and `fpga/check_templates.py` were re-run at the final HEAD: 8 / 8 OK.
* Formal results are in §3 (not part of the unit-test count).
* BLOCKED (not run, hardware only): real 5 TB SSD, FPGA board, NVIDIA GPU, VOID vs NVIDIA, energy counters, RTL on an
  FPGA, Kimi local checkpoint copy.


## 7. FPGA preparation (no FPGA claim)

* RTL review for synthesis: single clock, no latches after synthesis (checked by script), memories in SRAM / BRAM
  shape (one memory per lane after the R-phase fix).
* `fpga/vivado/build_engine2.tcl.template` now takes `@@QMX@@` (1 = MXFP4 QMV for Kimi); `fpga/check_templates.py`: no
  missing placeholders. Constraints keep `@@` placeholders for clock / pins: no board was chosen, nothing invented.
* SYNTH-EST (Yosys `synth_xilinx -family xcup`, small engine parameters, earlier phase): 233,255 LUT cells,
  21,018 FF, 140 DSP48E2, 530 RAMB36E2 + 16 RAMB18E2 — not the production engine, not a vendor result.
* Board requirements: `docs/H1_BOARD_REQUIREMENTS.md`, `docs/VOID_ZERO_FPGA_DEPLOYMENT.md`.
* **Needs the board + vendor tools:** vendor synthesis, place & route, timing closure, bitstream, on-board run.

## 8. ASIC preparation (no ASIC / tape-out claim)

**Generic ASIC-style synthesis (SYNTH-EST, Yosys 0.33 internal cell library, small engine parameters L 2, AW 10,
DMAX 16, IAW 6, QACT_AW 3, DDW 256, production-size QMV tile; `asic/scripts/synth_generic.ys`):**

| Build | Logic cells (generic) | Flip-flops | Memories kept as SRAM / ROM macros | Run |
|---|---|---|---|---|
| QMX 0 (no MXFP4) | 837,946 | 19,244 | 62 | 505 s, no latches |
| QMX 1 (MXFP4 QMV, Kimi) | 1,281,506 (+53 %) | 26,892 | 62 | 515 s, no latches |

Generic cells are not gates of any process: no area, timing or power follows from them. Memory list
(`results/a_items/asic_mem_list.json`, `asic/scripts/mem_list.py`; 62 memories, 19.06 Mbit): 16 × 4096×256 weight
banks, 16 × 4096×32 Q4 meta, 16 × 256×32 lane memories, 2 × 512×32 VPU data (2 read / 1 write port), 64×128
instruction memory, 8×512 activation buffer, 8×64 activation meta, and 9 small read-only microcode tables (ROM).
The first attempt mapped the memories to flip-flops (`memory_map`) and ended in `std::bad_alloc`; log kept.

| Step | Status | Needs |
|---|---|---|
| RTL synthesis readiness (elaborates, no latches, maps to generic logic) | done (SYNTH-EST, generic cells) | — |
| Timing constraints | template `asic/constraints/vz_engine2_axi.sdc.template` | target clock from a PDK + floorplan |
| Memory architecture (inferred memories → SRAM macros) | macro list from the generic synthesis | **SRAM compiler** |
| Power estimate | prepared (activity from HDL-SIM VCD possible) | **PDK liberty + power tool** |
| DFT | plan: full-scan flip-flops, MBIST per SRAM macro, JTAG / boundary scan | DFT tool + PDK |
| Technology synthesis, STA, P&R, sign-off, tape-out | BLOCKED | **PDK, tools, foundry** |

## 9. Laptop + 5 TB external SSD (prepared, not run on that hardware)

* `tools/vz_kimi_hub.py mirror [first-last]`: copies checkpoint shards to the SSD (`VZ_KIMI_CACHE`), resumes from
  `.part` files, keeps ≥ 20 GB free, checks exact size and the hub's SHA-256 (bad copies renamed `.part.bad`, never
  deleted), writes `mirror_state.json`; later runs read local shards first and never re-download.
* Temp management: `/dev/shm` images from killed runs are removed at the next start (`tests/test_full_model_engine.py`).
* Offline test: `tests/test_kimi_hub_cache.py` 5 / 5.
* **Needs the laptop + SSD:** the 1.56 TB mirror itself, measured SSD bandwidth, Kimi runs from the local copy, long context.

## 10. Errors and re-runs (kept, not hidden)

| Event | Outcome |
|---|---|
| `test_full_model_engine` OOM-killed while the Kimi run shared the machine (R-1) | FAIL recorded; isolated re-run 1 also OOM-killed (concurrent jobs — operator error); root contributor: 8.6 GB of `/dev/shm` images leaked by killed runs → fixed (3d8fc94) |
| QMV formal (MXF 0) OOM-killed by a concurrent job | kept as `_OOMKILLED`; re-run alone: PROVEN |
| First Kimi HDL layer replay too slow (full-memory load / dump per program) | interrupted, log kept; harness fixed (load / dump only used words) |
| Generic ASIC synthesis with `memory_map` / `-flatten` | `std::bad_alloc` / OOM-kill, logs kept; script changed to keep memories as SRAM macros |
| QMV OUTS 8 formal | TIMEOUT (3 h) |
| Whole-mesh delivery bound (z3) | TIMEOUT |

**Pending tests:** none in the regression. Not run: the items of §5 (development) and the hardware-only items above.

**Progress (from `VOID_ZERO_MASTER_PROGRESS.md`, fixed item list and scoring):** software 79 % (91 % before the 8
Kimi-speed items S12–S19 were added), architecture 70 %, RTL 72 %, formal 75 %, tests 100 %; FPGA readiness 67 % (33 % of its items blocked by the board), ASIC readiness 42 %
(50 % blocked by a PDK / SRAM compiler / tools). Hardware readiness is preparation only — nothing ran on hardware.

## 11. After the hardware arrives

1. **Laptop + SSD:** `VZ_KIMI_CACHE=/mnt/ssd/kimi python3 tools/vz_kimi_hub.py mirror 1-<N>`; re-run Kimi whole model from the
   local copy; build the dense PackStore once (`tools/vz_kimi_generate.py --pack q8 --store /mnt/ssd/kimi_pack`, then
   `PackStore.verify_all()`); measure SSD bandwidth and the time per token with the packed weights; run the
   long-context (> 2048) DSA test.
2. **FPGA board:** fill the `@@` placeholders (clock, pins, memory part) in `fpga/constraints/` and the Vivado template;
   vendor synthesis + timing; load; run the existing board testbench programs on the board and compare memory bit for bit
   with the device model (`rtl/tb/tb_engine2_axi.sv` sequences); only then measure cycles, frequency and tokens/s.
3. **ASIC:** choose a PDK; generate SRAM macros for the memory list; technology synthesis with the SDC template; STA;
   power from HDL-SIM activity; DFT insertion.
4. Then, and only then, compare against GPUs.

## 12. Kimi speed work (after the pre-hardware completion; CPU unless marked)

Details and every number: `docs/KIMI_SPEED_BOTTLENECKS.md`.

* **Bottlenecks measured** on the real whole-model run: B1 dense BF16 re-read every token (111.5 of 135 GB per
  token, 82 %); B2 synchronous expert fetch without cache (364–462 s of 849–947 s per decode token); B3 numpy BF16
  compute (≈ 1 GB/s).
* **B1 done (CPU):** dense matrices as VOID Q8G64 with an outlier split for the massive activation channels (C
  quantiser `vz_quant_bf16`). Whole model, 93 layers: **same tokens as BF16** (" Paris" "." " Paris"), top-10 overlap
  10 / 9 / 10, max |Δ logit| 0.24, routed experts 94–98 % identical; dense bytes per forward **109.2 → 58.3 GB**;
  dense kernel 36 s for 3 forwards. The one-time packed copy (PackStore: atomic, SHA-256, resume) was checked on real
  weights (layer 0: bit-identical, BF16 not fetched, 22.6 → 4.7 s on this container's disk).
* **B2 measured, decided:** within 24 GB an LRU expert cache gets 0 % hits (each token sweeps 25.8 GB of experts);
  a layer-pinned cache 10–15 % (ARCH replay of real routes). Predicting the next layer's experts from earlier
  activations: 46–49 % recall at 16, 64–74 % at 48 (CPU, real weights) — in a bandwidth-bound decode a speculative
  fetch costs more bytes than it hides, so it is not used.
* **Not claimed:** any tokens/s on the laptop. The time per token there is (bytes per token) / (measured SSD
  bandwidth) + unhidden compute; ≈ 84 GB per decode token after B1 (ARCH from measured bytes).

* **Phase V (3X directive), measured first** (`docs/KIMI_SPEED_BOTTLENECKS.md` §6): per-operation profile on real
  weights — compute is ≈ 2 % of a decode token on layers 0–3; quantisation, expert fetch and dense wait are the rest.
  Container disk 1.43–1.99 GB/s (not the laptop SSD). Decode cost model (ARCH): 83.9 GB per token, CPU compute
  28.5 s of which 9.5 s copies. Fixed: zero-copy expert tensors (bit-identical, copies removed); dense residency
  planner (bit-identical; decode reads −46 % on layers 0–3 with 1.61 GB resident; whole model −18 % at 14 GiB).
  No 3X / tokens/s / NVIDIA statement: that needs the fixed benchmark on real hardware on both sides.

* **S19 (done, measured):** non-blocking chunked expert fetch overlapped with the latent projection, shared expert and
  the dense prefetch; arrival-order compute with canonical reduction. Bit-identical; decode expert wait −19 %, decode
  wall −5.5 % (CPU, layers 0–3; fetch bandwidth-bound). Expert-history predictors measured on real routes: 32 % recall
  at 16 — not adopted. External projects analysed with licences (`docs/research/EXTERNAL_PROJECTS_ANALYSIS.md`):
  MoE-Infinity (Apache-2.0), ExpertFlow (MIT), Specter (no licence → ideas only); S²-MoE, StreamEP and the Apple
  ExpertFlow were not received. No code copied.

* **S²-MoE / StreamEP (second delivery, `docs/KIMI_SPEED_BOTTLENECKS.md` §8):** S²-MoE (MIT) and the StreamEP
  artifact (core StreamInfer code absent) analysed. Built: expert-sparse self-draft option with routing capture in the
  Kimi executor (+ test); speculation policy units (byte-cost gate, adaptive draft length; 5 tests); self-draft bytes
  model (ARCH: self-draft loses on the 24 GB laptop, a RAM-resident drafter needs up to 2.09× fewer bytes per token); barrier vs streaming EP
  model on real routes (ARCH: gains 1.15–1.69× only with engine-resident weights); streaming EP dispatch RTL
  `vz_ep_dispatch` — HDL-SIM on real routes, FORMAL proof, SYNTH-EST 1,542 LUT / 165 FF.
  Real-weight self-draft (CPU, one prompt, 3 positions): 16-expert control 3 / 3 tokens, top-10 10 / 10, logit delta
  ≤ 0.68; 4 experts 2 / 3 tokens, logit delta 3.8–5.3, routing capture 81 %, draft expert bytes −73 %.
  <!-- SELFDRAFT_REPORT -->

* **Cost-aware prefetch admission (S25, unit + ARCH eval on real routes, `docs/VOID_ZERO_MEMORY_ENGINE.md` §3):** a fixed
  prefetch larger than the compute window is worse than no prefetch with a FIFO I/O queue (stall up to +56 %);
  window-bounded admission is never worse; `p_min` trades wasted bytes for stall. Not yet wired into the executor.

**Resume point:** wire the admission unit (S25) into the executor with a runtime predictor; RAM-resident drafter; then the prefill (T > 1)
kernel path and multi-token verify with draft-route prefetch (`docs/VOID_ZERO_SPECULATIVE_DECODING.md`); then
per-tensor Q4 / Q8; then S15.

**Earlier resume point:** `docs/KIMI_SPEED_BOTTLENECKS.md` §4b — B1 phase 2 (per-tensor Q4 / Q8 by measured sensitivity,
validated end to end), the layer-pinned expert cache in `tools/vz_kimi_real.py`, the prefill (T > 1) kernel path, a
fixed benchmark harness with the mandatory metrics (S15).

Progress percentages: `VOID_ZERO_MASTER_PROGRESS.md`. Change log of this phase: `docs/CHANGELOG_PRE_HARDWARE.md`.
