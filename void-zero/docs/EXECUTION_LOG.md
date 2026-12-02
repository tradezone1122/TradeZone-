# EXECUTION LOG — Phase 10E / 11–15

Branch `claude/void-zero-memory-computing-qcfhzy`. Start: `93f79a2` (Phase 10 reports), 113/113 tests PASS.

| Step | Commit | What | Tests after |
|---|---|---|---|
| Phase 0 audit | `45378c6` | `docs/PHASE10E_AUDIT.md` | 113 PASS |
| 10E task 1 | `dad04d1` | predictive expert prefetch: VZX v1 `VPF`, engine hint/observe API, `prefetch_hint`, `olmoe_pf` | + test_void_prefetch 5 |
| 10E task 2 | `ffb8285` | engine paged F32/INT8 KV for the runtime (`attn_core` shared) | + test_void_kv 5 |
| 10E task 3 | `a22473a` | external storage hardening (max_files bug, integrity levels, probe-based disconnection) | test_external 6 → 11 |
| Phase 11 | `c37e7ad` | runtime trace, cycle-aware simulator, sweep, backend registry, architecture spec | + test_void_sim 5 |
| Phases 12–13 | `b013883` | FPGA verification attempt (UNVERIFIED), NVIDIA harness preflight | + test_nvidia_harness 5 |
| Phase 14 | `ef65b3e` | reproducibility manifests + 5-run re-measurement (corrects a 10D claim) | — |
| Phase 15 | `c31e648` | synthetic fixtures (`test_void_tiny`), classified test runner, `olmoe.void` weights → `auto` (compiled program byte-identical), final docs | **139 PASS, 0 FAIL, 0 SKIPPED** |
| Phase 16 | `683318c` | optional AMX-INT8 kernel (`VZ_AMX=1`) + quality/speed measurements | + test_amx 3 |
| Phase 16 | (this commit) | simulated expert placement study (`expert_groups`), report, status | **143 PASS, 0 FAIL, 0 SKIPPED** |

Notable events:
- A benchmark step that tried to drop the system page cache was blocked by the environment and removed (phase 8.1 rule);
  the phase 10C bench evicts only its own file.
- Vendor sites (`www.amd.com`, `docs.amd.com`, …) refused by the environment network policy (403 on CONNECT) → FPGA
  specifications marked UNVERIFIED.

## Phase 17 — final completion directive

| Step | Commit | What | Tests after |
|---|---|---|---|
| Security | `89b7ab4` | VZX/VZM loader validation, calibration dump points, fuzzer (14 crashes → 0), ASan/UBSan build | + test_security 9 |
| RTL | `745f36b` | QMV lane, tile, ring NoC, network interface, 4-tile cluster; HDL-simulation backend path; synthesis estimates | + test_rtl 6 |
| Quantisation | `940a7ba` | activation-aware Q4G64 for all matrices; Q8 reference; GGUF comparison | + test_quant_awq 5 |
| Simulator | `a85ce7b` | measured kernel-cost curve preset; new size microbenchmarks | + 1 test in test_void_sim |
| Docs / scripts | (this commit) | ISA_SPEC, API_REFERENCE, BUILD/INSTALLATION guides, TROUBLESHOOTING, MODEL_SUPPORT, MEMORY_ARCHITECTURE, ARCHITECTURE_SPEC, BENCHMARK_REPORT, QUANTIZATION_REPORT, FEATURE_STATUS, ROADMAP, completion_inventory.json, scripts/ | full regression |

Notable events:
- Yosys was killed (out of memory, 15 GB) synthesising the flat 4-tile cluster → blocks synthesised separately, cluster
  reported as a labelled sum.
- A background regression run hit the 30-minute background limit and was stopped; the full regression was re-run.
- Found that `olmoe_ppl1024.npy` equals `olmoe_en_wiki_eval.npy`; disclosed in the quantisation report.
- Models built (not in the repository): `olmoe-1b-7b-q4aw.vzm` (4.0 GB), `olmoe-1b-7b-q8.vzm` (7.4 GB).

## Final acceptance audit

| Step | What | Verification |
|---|---|---|
| Audit | clean rebuild (0 warnings, bit-identical rebuilds), every VOID LANG program compiled, component code inspected, per-instruction time share measured (`tools/vz_final_opshare.py`) | results/final/ |
| Storage tests | explicit free-space margin (`--free-margin-mb`, floor 256 MiB); default policy unchanged | test_storage_safety 21/21 (was 15/21) |
| KV sessions + scheduler | `vz_llm_kv_session_*`, `tools/vz_serve.py` | test_serve 5/5, ASan/UBSan clean |
| RTL epilogue | `rtl/vz_fp32.svh`, `rtl/vz_epi_lane.sv`, `vz_tile` `EPI = 1`, `tb_fp`, `tb_tile_epi` | test_rtl 9/9; bit-exact on OLMoE wq/wo |
| Kimi K3.1 Pro | repository metadata (config.json, file list) fetched — no weights | docs/MODEL_SUPPORT.md §3 |
| Final documents | docs/FINAL_*.md, `tools/vz_final_matrix.py` → docs/final_feature_matrix.json | full regression |

Notable events:
- The flat EPI = 1 tile first drove Yosys to 13.5 GB (stopped to protect the machine); cause: `fp_add` with
  data-dependent loop bounds (one lane alone exceeded 11 GB). Rewritten with fixed-width shifters → same results on
  28 142 vectors; the whole EPI tile then synthesised.
- A partial regression that was running while the library was rebuilt was stopped and the full regression re-run on
  the final code.
- Hugging Face metadata was reachable this time (earlier phases had no model-hub access); only `config.json` and the
  file listing were downloaded.

## Master directive — Milestone H1 (generic part) and S1

| Step | What | Verification |
|---|---|---|
| H1.1 | pipelined fp32 epilogue `EPI = 2`: `rtl/vz_fadd_pipe.sv` (3 stages), `vz_epi_prod.sv`, `vz_epi_pipe.sv`, row interleave 3, `stall` | test_rtl; `results/h1/hdl/epi2_*.json`, `ltp_regcut_*.txt`, `synth_xcup_*` |
| H1.2 | NoC packet types 7 (weight meta) / 8 (activation meta), `EPI` in `vz_tile_node` / `vz_cluster` | `results/h1/hdl/cluster_epi2_exp12_w_down.json` (96/96) |
| H1.3 | `rtl/vz_axi_tile.sv` + `tb_axi_tile.sv` (gaps, backpressure, HOLD, errors, reset) | test_rtl `test_axi_wrapper` |
| H1.4 | docs/H1_BOARD_REQUIREMENTS.md (R1–R11, board classes, checklist) | document; no board chosen or bought |
| H1.5 | `fpga/` templates (constraints, Vivado / Quartus, sources.f) | test_fpga_flow (consistency only; never run) |
| H1.6 | `src/vz_fpga.{h,c}` device layer + `VZ_BK_FPGA` VQMV offload with CPU fallback; MOCK software tile model | test_fpga_backend 12/12 (also ASan); `results/h1/fpga_mock_report.json` |
| S1 | `vz_llm_forward_batch` (one decode token per KV session, batched matmuls, per-row attention) + batched scheduler mode | test_serve 7/7 (also ASan); `results/s1/serve_*.json` |

Measured (this CPU host, 8 requests × 32 prompt + 32 new tokens, prefill included), results/s1/:
| Model | sequential tok/s | time-sliced | batched | identical to alone |
|---|---|---|---|---|
| qwen2.5-0.5b-q4 | 40.3 (39.6 rep.) | 40.2 | 87.4 (91.3 rep.) | yes |
| olmo-1b-q4mix | 17.5 | 18.1 | 31.2 | yes |
| olmoe-1b-7b-q4 | 19.3 | 18.5 | 25.8 | yes |
OLMoE gains least: in a batch the rows route to different experts, so expert matrices are shared less.

Problems met and fixed: testbench handshake race under stall; Verilator VARHIDDEN / DECLFILENAME (ports and loop
variables renamed, products moved to their own file); CAPS bit position; `ltp -noff` meaningless for Xilinx FD cells
(re-measured after deleting FF/SRL cells); libm name clash (`f32mul`/`f32add`); concurrent expert threads sharing one
device (device mutex → 0 fallbacks); K = 4864 rows counted separately as unsupported shape (`fpga_cpu`).
Why model logits through the MOCK device are not bit-identical to the CPU path: each VQMV row agrees to ~1e-7, but the
next instruction's int8 activation quantisation can flip one rounding; greedy tokens are identical.

**Resume point:** S3 (MXFP4 import + kernel + VQMV dtype, gate: bit-exact dequantisation vs reference), then S8
(coverage-guided fuzzing to 10⁶ executions + TSan), then S2 (expert-parallel simulator, OLMoE error ≤ 15%), S4, H2+.
Hardware steps H1.4 (board choice), H1.5 (P&R), H1.7 (real-board acceptance) wait for the owner (blockers B1/B2).
