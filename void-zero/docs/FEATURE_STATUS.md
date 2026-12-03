# VOID ZERO — Feature Status

**Superseded by docs/FINAL_FEATURE_MATRIX.md (final acceptance audit).** Kept for history; the rows below are NOT
updated. Current status of S2–S7 and H2–H9: docs/FINAL_FEATURE_MATRIX.md, docs/H2_H9_RTL.md,
docs/ARCHITECTURE_REVIEW.md and VOID_ZERO_COMPLETE_DEVELOPMENT_REPORT.md.

Human-readable view of `docs/completion_inventory.json` (machine-readable source). Legend: **COMPLETE** = implemented and tested on this machine; **PARTIAL** = works with a stated limitation; **SIMULATED** = cycle model only; **RTL PROTOTYPE** = RTL verified in HDL simulation, not hardware; **DESIGN** = specified, not built; **NOT IMPLEMENTED** = absent; **BLOCKED** = cannot be done here; dependency named.

No completion percentage is computed. BLOCKED is never counted as COMPLETE.

| Area | Component | Status | Evidence | Tests | Remaining | External dependency |
|---|---|---|---|---|---|---|
| software | VOID LANG v0 (+prefetch_hint) | **COMPLETE** | lang/*.void; OLMoE/OLMo/Qwen programs bit-exact vs engine | test_voidc, test_void_model, test_void_dense, test_void_tiny | new constructs for new architectures (sparse attention, shared experts) | — |
| software | voidc compiler, VOID IR, passes, register allocation, VZX writer | **COMPLETE** | tools/voidc | test_voidc, test_void_tiny | placement directives for multi-tile hardware (spec) | — |
| software | VOID ISA v0 + v1 (VPF), load-time validation, semantics spec | **COMPLETE** | docs/ISA_SPEC.md; validator in src/vz_rt.c | test_void_isa, test_security | v1 opcodes VDMA/VQMVG/VSYNC are spec only | — |
| software | VZX format: versioning, validation, malformed/corrupt rejection, v0 compatibility | **COMPLETE** | 0 crashes in 600 fuzzed programs (14 before fix incl. VZM) | test_security, test_void_prefetch | per-file checksum (integrity of the program itself) not in the format | — |
| software | Runtime CPU reference backend | **COMPLETE** | bit-exact programs, trace, stats | test_void_model, test_void_moe, test_void_dense | — | — |
| software | Runtime NDP backend | **PARTIAL** | emulated device process on the same CPU | test_ndp | physical near-data hardware | hardware |
| hardware | Runtime FPGA backend | **BLOCKED** | declared, set_backend returns -2 with reason | test_void_sim | device + driver | FPGA board, vendor tools |
| software | Hardware-neutral backend registry (capabilities, fallback, no false hardware claims) | **COMPLETE** | vz_rt_backend_info | test_void_sim | — | — |
| software | Q4G64/Q8G64/F32 VNNI kernels, Exact Mode | **COMPLETE** | bit-exact, thread-count independent | test_vz, test_amx | non-AVX-512 fallback | — |
| software | AMX-INT8 prefill (opt-in, approximate) | **COMPLETE** | prefill x2.1-2.4 Qwen; ppl -0.44..+0.07% | test_amx | — | — |
| software | Activation-aware Q4G64 (all matrices incl. wo and experts) | **COMPLETE** | held-out ppl gap to Q8 +1.3..3.6% (was +5.1..10.6%), better than GGUF q4_0 | test_quant_awq | error feedback (GPTQ-like); OLMo/Qwen re-quantisation | — |
| software | Memory planner, adaptive allocation, residency | **COMPLETE** | docs/07, docs/08 | test_vz, test_storage_safety | — | — |
| software | Streaming, expert cache, eviction, prefetch | **COMPLETE** | +28% decode with prefetch (distinct) | test_void_stream, test_void_prefetch | — | — |
| software | Paged KV F32/INT8 | **COMPLETE** | OLMoE INT8 ppl +0.28% | test_void_kv | compressed/latent KV | — |
| software | Memory limits, pressure handling, integrity, recovery | **COMPLETE** | 0 OOM kills vs 10/14 | test_vz, test_storage_safety | — | — |
| architecture | DMA abstraction (VDMA) | **DESIGN** | spec; software streaming does the transfers | — | ISA opcode + hardware DMA engine | — |
| software | External SSD support (detect, index, fingerprint, disconnect) | **COMPLETE** | simulated loop-device volume | test_external | — | — |
| hardware | 5 TB physical external SSD acceptance | **BLOCKED** | acceptance procedure prepared (docs/10C, vz_hw_suite.sh) | — | run on the device | physical SSD + path approval |
| software | Qwen2.5-0.5B, OLMo-1B, OLMoE-1B-7B | **COMPLETE** | vs PyTorch + bit-exact VOID LANG | test_vz, test_void_model, test_void_dense | — | — |
| software | Kimi K3.1 Pro (requested) | **BLOCKED** | no checkpoint/config/tokenizer available; gap analysis in docs/MODEL_SUPPORT.md | — | adapter, MXFP4, attention variant, multimodal | checkpoint |
| architecture | Cycle-aware simulator | **SIMULATED** | errors vs CPU: OLMo -7%, Qwen +4%, OLMoE +26% (cpu4_kernel_curve) | test_void_sim | expert-parallel CPU modelling; calibration against real VOID/FPGA hardware | hardware for calibration |
| hardware | RTL: QMV lane, compute tile (decoder/control, banks, errors, counters) | **RTL PROTOTYPE** | bit-exact on real OLMoE weights in HDL simulation; lint clean; ~32k LUT/120 BRAM36 per tile (estimate) | test_rtl | on-tile epilogue, Q8/F32 lanes, vector unit, attention unit | — |
| hardware | RTL: ring NoC, network interface, 4-tile cluster | **RTL PROTOTYPE** | bit-exact through the NoC (HDL simulation) | test_rtl | 2-D mesh, multiple DMA ports, external memory controller | — |
| hardware | FPGA implementation (P&R, timing, board run) | **BLOCKED** | board specs UNVERIFIED (vendor sites unreachable) | — | everything | FPGA board + vendor tools |
| hardware | Physical VOID processor | **DESIGN** | architecture docs/15, PHASE11 spec, RTL prototype | — | design team, PDK, tape-out | silicon process |
| evaluation | Comparison with NVIDIA GPUs | **BLOCKED** | harness with preflight; refuses to produce numbers without a GPU | test_nvidia_harness | measurements | NVIDIA GPU machine |
| evaluation | Energy per token | **BLOCKED** | no energy counters in this VM | — | measurements | RAPL/board sensors |
| software | Security audit: malformed files, invalid instructions, API bounds, ASan/UBSan | **COMPLETE** | docs/SECURITY_AUDIT.md | test_security | TSan, coverage-guided fuzzing | — |
| software | Benchmark reproducibility (manifests, >=5 runs, statistics) | **COMPLETE** | tools/vz_repro.py | — | older results have no manifest | — |
| project | Documentation set | **COMPLETE** | docs/*.md | — | — | — |
| objective | GPU independence on VOID hardware | **BLOCKED** | complete models run on the VOID software stack on a CPU only | — | VOID hardware | hardware |
| objective | Compete with / outperform NVIDIA | **BLOCKED** | no GPU, no VOID hardware | — | hardware + GPU measurements | hardware |

Status counts: COMPLETE 18, PARTIAL 1, BLOCKED 8, DESIGN 2, SIMULATED 1, RTL PROTOTYPE 2.
