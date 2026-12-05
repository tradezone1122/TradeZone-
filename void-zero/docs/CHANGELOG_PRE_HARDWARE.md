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
