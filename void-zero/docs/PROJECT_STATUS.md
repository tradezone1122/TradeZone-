# VOID ZERO — PROJECT STATUS (after Phase 17)

**Superseded by docs/FINAL_PROJECT_STATUS.md (final acceptance audit).** Kept for history.

Legend: COMPLETE · PARTIAL · SIMULATED · RTL PROTOTYPE · DESIGN · NOT IMPLEMENTED · BLOCKED. "Software" = runs on this
CPU; "SIMULATED" = cycle model; "HDL SIMULATION" = RTL run in a Verilog simulator. **Nothing below is a measurement of
VOID hardware (none exists).** Component-level detail: docs/FEATURE_STATUS.md and docs/completion_inventory.json.

## Final objectives
| Objective | Status | Evidence / reason |
|---|---|---|
| A. Run complete AI models on VOID hardware without NVIDIA GPUs | **BLOCKED** | complete models run on the VOID software stack (language → compiler → ISA → runtime) on a CPU; the RTL of the matrix path is verified in simulation only; no VOID hardware, no FPGA |
| B. Compete with / outperform NVIDIA | **BLOCKED** | no NVIDIA GPU and no VOID hardware; the harness refuses to produce numbers (docs/PHASE13). No superiority claim is made |

## Final evaluation, categories A–J
| Cat. | Area | Status | Evidence | Tests | Remaining work | External dependency |
|---|---|---|---|---|---|---|
| A | Software stack (VOID LANG, compiler, ISA, VZX, runtime, kernels, security) | **COMPLETE** (software) | bit-exact programs for 3 models; validated loaders (libFuzzer 10⁶ executions per loader, 0 crashes after 3 VZX fixes; TSan race fixed); docs/ISA_SPEC.md | test_voidc, test_void_*, test_vz, test_security, test_amx, test_threads_tiny | new ISA ops for new architectures; TSan on the real-model streaming suites (memory) | — |
| B | Model execution | **COMPLETE for 3 models** (Qwen2.5-0.5B, OLMo-1B, OLMoE-1B-7B) on CPU; requested "Kimi K3.1 Pro" **BLOCKED** | docs/MODEL_SUPPORT.md | test_vz, test_void_model, test_void_dense | adapters, MXFP4 checkpoint reader + RTL lane, attention variants, multimodal | checkpoint of the requested model |
| C | Memory architecture | **COMPLETE in software**; DMA instruction DESIGN; 5 TB physical SSD **BLOCKED** | docs/MEMORY_ARCHITECTURE.md | test_void_stream, test_void_prefetch, test_void_kv, test_external, test_storage_safety | VDMA opcode; real-SSD acceptance run | physical SSD |
| D | Quantisation | **COMPLETE** (Q4G64, Q8G64, mixed, activation-aware Q4G64) | OLMoE held-out ppl gap to Q8 +1.3…3.6% (was +5.1…10.6%), better than llama.cpp q4_0, same size/speed (docs/QUANTIZATION_REPORT.md) | test_quant_awq | error-feedback quantisation; other models | — |
| E | Simulator | **SIMULATED / PROTOTYPE** | vs measured CPU: OLMo −7%, Qwen +4%, OLMoE +26% (docs/BENCHMARK_REPORT.md §5) | test_void_sim | expert-parallel modelling; calibration with real hardware | hardware |
| F | RTL | **RTL PROTOTYPE** (lane, tile, pipelined epilogue, NoC with metadata packets, 4-tile cluster, AXI wrapper) | bit-exact on real OLMoE weights in HDL simulation; lint clean; synthesis estimates (docs/HARDWARE_DESIGN.md §6a) | test_rtl | Q8/vector/attention units, memory controller, mesh NoC | — |
| G | FPGA | **BLOCKED** (generic part done) | wrapper + flow templates + `VZ_BK_FPGA` code against a MOCK device (test_fpga_backend); requirements docs/H1_BOARD_REQUIREMENTS.md | test_fpga_backend, test_fpga_flow | board top, place & route, timing, real driver, on-board run | FPGA board + vendor tools |
| H | Physical VOID processor | **DESIGN / RESEARCH** | architecture (docs/15, PHASE11 spec) + RTL prototype | — | full design, verification, PDK, tape-out | silicon process, team, funding |
| I | NVIDIA comparison | **BLOCKED** | harness preflight complete | test_nvidia_harness | measurements | NVIDIA GPU machine |
| J | Energy | **BLOCKED** | no energy counters in this VM; no power model for the RTL | — | measurement on real hardware; RTL power estimation | hardware / vendor power tools |

## Tests
Latest full regression (master directive, 25 suites): **207 PASS, 0 FAIL, 0 SKIPPED** (docs/FINAL_TEST_RESULTS.md). Earlier record kept below.

Phase-17 regression (`tools/run_tests.py`, 21 suites): **158 PASS, 6 FAIL, 0 SKIPPED**; 7 hardware / external acceptance
tests BLOCKED (docs/TEST_RESULTS.md). The 6 FAIL are all `test_storage_safety`, all caused by the storage tools'
free-space safety margin (12.6 GiB required, 5.9 GiB free after the phase-17 model files); the tools and tests are
unchanged since phase 16 (18/18 PASS). They stay FAIL until disk space is freed (owner decision).
New in phase 17: test_security 9, test_rtl 6, test_quant_awq 5, test_void_sim +1.

## Failed / corrected claims (kept visible)
- docs/10D "VOID prefill +20–35% vs engine" → within noise under the 5-run protocol (docs/PHASE14).
- Phase 17: q4aw prefill looked +17% "distinct" vs q4 in a sequential run → interleaved re-measurement: within noise
  (same format and kernels; docs/QUANTIZATION_REPORT.md §4).
- Phase 17: simulator kernel curve v1 under-predicted OLMo by 31% → cause identified (Q8 sizes missing), v2 −7%;
  OLMoE still +26% (docs/BENCHMARK_REPORT.md §5).
- Phase 17 data hygiene: `olmoe_ppl1024.npy` is identical to `olmoe_en_wiki_eval.npy` (reported separately).
- Simulator over-predicted OLMo on the CPU by +52% in phase 11 (constant-efficiency preset, kept unchanged).
