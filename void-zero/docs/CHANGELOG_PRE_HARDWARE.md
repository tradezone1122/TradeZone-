# VOID ZERO — change log, FINAL PRE-HARDWARE phase

Branch `claude/void-zero-memory-computing-qcfhzy`. Nothing was deleted: every failed / interrupted / OOM-killed run is
kept next to its re-run (`*_OOMKILLED*`, `*_INTERRUPTED*`, `regenerated_by_rerun/`). VZM / VZX formats unchanged;
VZX-H backward compatible; no NVIDIA / CUDA dependency added. Labels: CPU, ARCH-SIM, HDL-SIM, FORMAL, SYNTH-EST.

| Commit | Area | Change | Label |
|---|---|---|---|
| 97e84eb | RTL | MXFP4 in the QMV path (`vz_mx_lane`, tile OP_QMVX, epilogue mx mode, QMVD flags bit 1, engine param `QMX`; default 0 = unchanged) | HDL-SIM |
| b2d42a0 | tools | BF16 on the QMV path as four Q4G64 planes, no new RTL (`vz_a5.bf16_*`, `tests/test_rtl_qmv_bf16.py`) | HDL-SIM |
| faee83c | Kimi | capture of real layer 0-1 intermediates for HDL replay (`tools/vz_kimi_capture.py`) | CPU |
| d3016e4 | tests | isolated re-run 1 of `test_full_model_engine`: FAIL (OOM-kill, concurrent jobs) recorded, not hidden | CPU |
| b3623c4 | formal | QMV unit MXF 0 / 1, 6 configurations PROVEN; OOM-killed attempt kept | FORMAL |
| b793777, ad6b8e6 | tests | Kimi BLOCKED entry in `tools/run_tests.py` with the measured whole-model CPU times | CPU |
| e56e70e, 1214346 | laptop/SSD | Kimi streamer: external-SSD mirror (resume, free-space guard, size + hub SHA-256 check, local reads first, no re-download); 5 / 5 offline tests | CPU |
| e3e98c5 | Kimi HDL | real KDA core (conv, l2norm, gate, delta rule 96 heads, gated RMSNorm), SiTU, AttnRes, 2 real MXFP4 experts on engine2; every program bit-exact vs model. `asic/` templates | HDL-SIM |
| 3d8fc94 | tests | `test_full_model_engine` removes `/dev/shm` images left by killed runs (they held 8.6 GB of RAM) | — |
| 0c8d3a5 | docs | Kimi execution report, formal report §2.12, `tools/vz_master_progress.py` | — |
| (this commit) | FPGA | `@@QMX@@` generic in `fpga/vivado/build_engine2.tcl.template`; FPGA readiness §8; this change log | — |

Later commits of this phase (final regression, isolated re-runs, master progress, final report) are listed in
`VOID_ZERO_MASTER_PROGRESS.md` ("last commit") and in `git log`.

## Kimi speed phase (after the pre-hardware completion)

| Commit | Area | Change | Label |
|---|---|---|---|
| 1240d05 | B1 | C quantiser `vz_quant_bf16` (BF16 → Q8G64 / Q4G64), `tools/vz_kimi_pack.py` (outlier split, `KimiPacked`), real-matrix study | CPU |
| 8c88d1b | docs | `docs/KIMI_SPEED_BOTTLENECKS.md`: B1–B3 with measured evidence | — |
| fb6ca7f | B2 | expert-cache policy replay on real routes; route-prediction study script | ARCH |
| f4e7127 | B1 | PackStore (one-time packed copy: atomic, SHA-256, resume); `--store`; 8 tests | CPU |
| 3151e47 | B1 | whole model with dense Q8 + split: same tokens as BF16, dense bytes 109.2 → 58.3 GB / forward | CPU |
| 5cc23be | B1 | PackStore real-weight check: bit-identical, BF16 not fetched | CPU |
| feb7357 | B2 | early-fetch recall on real activations (46–49 % at 16); decision: no speculative fetch | CPU |
| (this commit) | progress | S12–S16 added to the master progress; affected suites re-run (90 OK); final report §12 + resume point | — |
| c03e856 | phase V | per-op profile (real weights), container-disk benchmark, decode cost model; zero-copy expert tensors (bit-identical) | CPU / ARCH |
| b9b279a | phase V | dense residency planner: bit-identical, decode reads −46 % on layers 0–3; whole model −18 % at 14 GiB | CPU / ARCH |
| 755d0f0 | research | PHASE 0/1 inference research report; multi-token verify bytes model on real routes (1.64–2.5× fewer bytes) | ARCH |
| (this commit) | S19 | non-blocking chunked expert fetch on its own pool, overlapped with latent / shared expert and the dense prefetch: bit-identical, decode expert wait −19 %, decode wall −5.5 % | CPU |
| (this commit) | S19b | arrival-order expert compute with canonical-order reduction (bit-identical under reversed arrival) | CPU |
| (this commit) | S21 | history / nearest-trace expert predictors on real routes: 32 % recall @16 — not adopted | CPU |
| (this commit) | S22 | external projects analysed (MoE-Infinity Apache-2.0, ExpertFlow MIT, Specter no licence → ideas only); new docs: memory, intelligence, speculative decoding, Kimi benchmark, GPU comparison, acceleration architecture, new architecture | — |
| (this commit) | S2-MoE / StreamEP | second delivery analysed (S2-MoE MIT; StreamEP artifact without its StreamInfer code); expert-sparse self-draft option in the Kimi executor (+ test); speculative policy units (+5 tests); self-draft vs RAM-resident drafter bytes model; barrier vs streaming EP model on real routes; S19b real-weight A/B | CPU / ARCH |
| 2026-12-05 | R10/F9 | vz_ep_dispatch: yosys-parsable index (int casts removed), FORMAL k-induction safety proof + 3 mutation checks, resynthesised 1,542 LUT / 165 FF | FORMAL / SYNTH-EST |
| 2026-12-05 | S25 | cost-aware prefetch admission unit + 3 tests; ARCH trace eval on real Kimi routes (FIFO over-issue worse than no prefetch) | ARCH |
| 2026-12-05 | S15 / S25 | benchmark harness (one process per config and round, all metrics) + admission wired into the Kimi executor (bit-identical) | CPU |
| 2026-12-05 | S26 | I/O scheduler (coalesced runs, demand-first priority): TPOT −10.0 %, prefill −16.7 %, expert wait 22.9 → 4.5 s, peak RAM +2.9 GB | CPU |
| 2026-12-05 | S27 / S28 / S29 | per-tensor Q4/Q8 format map + per-role check; multi-token verify with KDA snapshots + rollback; draft engine v0 (exact greedy loop) | CPU |
| 2026-12-05 | S24 | self-draft on real weights: 16-expert control 3/3, 4 experts 2/3 (routing capture 81 %, draft expert bytes −73 %) | CPU |
| 2026-12-05 | S30 | multiplicative acceleration ledger (one baseline 897.8 s, 10 categories, staged, Amdahl); 1600x not reached | CPU + ARCH |
| 2026-12-05 | X1–X5 | execution-architecture doc; compute-in-memory model (162× / 48× less data at 16 / 64 engines) | ARCH |
| 2026-12-05 | S31 / S32 / A12 | VOID MASSIVE PARALLEL: scheduler + simulator (16–1600 units, 4 interconnects; hierarchical chosen), logical-worker expert engine in the real executor (bit-identical 1–1600 workers), parallel docs | ARCH + CPU |
| 2026-12-05 | fix | MemoHub byte cap after an OOM kill (log kept) | — |
| 2026-12-06 | S33 | execution checkpoint / resume of the Kimi executor (atomic, SHA-256; bit-identical after resume) | CPU |
| 2026-12-06 | S34 / H10 | dynamic rebalancing: ParallelExperts sched=dynamic (bit-identical) + rtl/vz_task_pull.sv (HDL-SIM on real routes, k-induction proof, SYNTH-EST) | CPU + HDL-SIM + FORMAL + SYNTH-EST |
| 2026-12-06 | S35 / S36 | Kimi runtime composing the existing engines (monitoring, fault -> restore -> retry); distributed-memory placement of the exact Kimi tensors | CPU + ARCH |
| 2026-12-06 | A13 | interconnect v2: crossbar, cluster size, dataflow sync, barrier tree, exact KDA split (1600 units 1.483 -> 1.237 ms) | ARCH |
| 2026-12-06 | S37 | multi-token verify cost T=1-4 (1.84x for 4 tokens) and discrepancy localised (layer-1 MoE, 2nd token) — not claimed exact | CPU |
| 2026-12-06 | fix | parallel_check result-key clash; queue deadlock (pgrep matched waiters); logs kept | — |

## Hardware phase without hardware (2026-12-06)

| Commit | Area | Change | Label |
|---|---|---|---|
| 6cc225b | A9 | SECDED ECC codec (`rtl/vz_ecc_secded.sv`), proven K 8/32/64; on every VC-mesh link, fault injection, counters | FORMAL / HDL-SIM / SYNTH-EST |
| 1da8bc9 | A10, R7, F8 | TANH op 21; real Kimi BF16 matrices on engine2; fp32 split adder proven | HDL-SIM / FORMAL |
| dd00433 | R9 | real Kimi BF16 matrices on the 3-engine mesh top, bit-exact | HDL-SIM |
| 035f7e9 | A6, C3, F8 | TOPKD (`rtl/vz_topk_radix.sv`, engine2 op 10) + RELU op 22: DSA indexer over 4096 positions; full-scan insertion tool on 6 blocks; fmul TIMEOUT recorded; `test_vzxh_clip` updated (ops 21 / 22 now defined) | HDL-SIM / FORMAL / SYNTH-EST |
| e9ce414 | A9 | SECDED-protected memory words `rtl/vz_mem_ecc.sv` (K 32 → 39-bit), fault injection, counters | HDL-SIM / SYNTH-EST |
| a340953 | F4 | engine2 formal properties extended to TOPKD; PROVEN, mutation caught | FORMAL |
| e1a913a | F8 | pipelined fp32 multiplier == fp_mul by split proof | FORMAL |
| 739352e | A9 | scrubbing (write-back + patrol, `SCRUB` param, default off) | HDL-SIM / SYNTH-EST |
| 48ccb4b | C4 | March C- MBIST `rtl/vz_mbist.sv` + SRAM wrapper `rtl/vz_sram_wrap.sv` | HDL-SIM / SYNTH-EST |
| 1791ac3 | C3 | UPF power-intent template (not verified) | — |
| 7beb053 | F8 | ATTD command sequencer PROVEN; FORMAL-only debug ports in `rtl/vz_attn2.sv` | FORMAL |
| 21da5b8 | F2 | QMV OUTS 8 smaller configuration TIMEOUT recorded | FORMAL |
| ef0066a | R-1 | Regression 2026-12-11: 23/23 suites pass (full_model_engine run per test); 5 interruptions recorded, all rerun | CPU / HDL-SIM |
| (this commit) | VOID AI P1/P3 | Repository audit for the VOID AI directive; project analyzer + persistent incremental project memory `tools/vz_ai.py` (8 tests, 5/5 mutants); 9 VOID AI docs | CPU |
