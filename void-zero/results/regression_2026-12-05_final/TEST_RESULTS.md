# TEST RESULTS (2026-12-04T23:54:37)

Produced by `python3 tools/run_tests.py`. Errors are counted as FAIL; SKIPPED is never counted as PASS.

| Suite | PASS | FAIL | SKIPPED | Time |
|---|---|---|---|---|
| test_amx | 3 | 0 | 0 | 18 s |
| test_bench | 8 | 0 | 0 | 0 s |
| test_cluster | 7 | 0 | 0 | 22 s |
| test_e2e_hw_path | 1 | 0 | 0 | 168 s |
| test_e2e_stack | 3 | 0 | 0 | 928 s |
| test_external | 11 | 0 | 0 | 102 s |
| test_fpga_backend | 12 | 0 | 0 | 91 s |
| test_fpga_board_engine2 | 4 | 0 | 0 | 113 s |
| test_fpga_flow | 3 | 0 | 0 | 0 s |
| test_full_model_engine | 4 | 0 | 0 | 8966 s |
| test_h1_recal | 2 | 0 | 0 | 20 s |
| test_kimi_adapter | 9 | 0 | 0 | 13 s |
| test_kimi_hub_cache | 5 | 0 | 0 | 0 s |
| test_kimi_ops | 7 | 0 | 0 | 0 s |
| test_kimi_real | 3 | 0 | 2 | 4 s |
| test_multi_engine_e2e | 4 | 0 | 0 | 2625 s |
| test_multi_engine_full_model | 1 | 0 | 0 | 2210 s |
| test_mx_pack_d2 | 3 | 0 | 0 | 13 s |
| test_mxfp4 | 7 | 0 | 0 | 1 s |
| test_ndp | 6 | 0 | 0 | 89 s |
| test_nvidia_harness | 5 | 0 | 0 | 168 s |
| test_ops2 | 17 | 0 | 0 | 0 s |
| test_quant_awq | 5 | 0 | 0 | 0 s |
| test_quant_gptq | 4 | 0 | 0 | 0 s |
| test_rtl | 13 | 0 | 0 | 239 s |
| test_rtl_a2_stream | 2 | 0 | 0 | 34 s |
| test_rtl_a5 | 9 | 0 | 0 | 291 s |
| test_rtl_dma_mo | 2 | 0 | 0 | 2 s |
| test_rtl_dma_w | 3 | 0 | 0 | 174 s |
| test_rtl_engine | 11 | 0 | 0 | 11 s |
| test_rtl_fmt | 2 | 0 | 0 | 1 s |
| test_rtl_fmul | 1 | 0 | 0 | 1 s |
| test_rtl_mesh_host_axil | 2 | 0 | 0 | 52 s |
| test_rtl_mesh_vc | 2 | 0 | 0 | 73 s |
| test_rtl_multi_engine | 3 | 0 | 0 | 89 s |
| test_rtl_multi_engine_r2 | 4 | 0 | 0 | 161 s |
| test_rtl_mx_lane | 1 | 0 | 0 | 2 s |
| test_rtl_noc_vc | 2 | 0 | 0 | 6 s |
| test_rtl_qmv_bf16 | 3 | 0 | 0 | 34 s |
| test_rtl_qmv_mx | 4 | 0 | 0 | 139 s |
| test_rtl_simd | 10 | 0 | 0 | 66 s |
| test_rtl_topk | 8 | 0 | 0 | 41 s |
| test_security | 10 | 0 | 0 | 19 s |
| test_serve | 7 | 0 | 0 | 3 s |
| test_storage_safety | 21 | 0 | 0 | 3 s |
| test_threads_tiny | 3 | 0 | 0 | 2 s |
| test_void_dense | 6 | 0 | 0 | 173 s |
| test_void_isa | 7 | 0 | 0 | 7 s |
| test_void_kv | 5 | 0 | 0 | 23 s |
| test_void_model | 5 | 0 | 0 | 50 s |
| test_void_moe | 6 | 0 | 0 | 23 s |
| test_void_parallel | 1 | 0 | 0 | 52 s |
| test_void_prefetch | 5 | 0 | 0 | 47 s |
| test_void_sim | 10 | 0 | 0 | 7 s |
| test_void_stream | 9 | 0 | 0 | 60 s |
| test_void_tiny | 1 | 0 | 0 | 1 s |
| test_voidc | 9 | 0 | 0 | 3 s |
| test_vz | 40 | 0 | 0 | 11 s |
| test_vzx2h2_q8pair | 2 | 0 | 0 | 0 s |
| test_vzxh_clip | 5 | 0 | 0 | 21 s |
| **Total** | **368** | **0** | **2** | |

## Not PASS
- **SKIPPED** `test_kimi_real.TestKimiRealLayers.test_layers_0_3_vs_reference_and_state`: opt-in (VZ_KIMI_NET=1): streams real Kimi K3.1 weights from huggingface.co
- **SKIPPED** `test_kimi_real.TestKimiRealLayers.test_reader_bytes`: opt-in (VZ_KIMI_NET=1): streams real Kimi K3.1 weights from huggingface.co

## BLOCKED (acceptance tests that need hardware absent from this machine)
| Test | Why blocked | Doc |
|---|---|---|
| Real external SSD (~5 TB) acceptance test | no physical external SSD attached | docs/10C |
| FPGA backend (VZ_BK_FPGA) on a REAL board (test_fpga_backend against hardware, measured cycles/row, H1.7) | no FPGA board / driver; only the MOCK software model runs here | docs/H1_BOARD_REQUIREMENTS.md |
| NVIDIA GPU benchmark (llama.cpp CUDA) | no NVIDIA GPU/driver/CUDA | docs/PHASE13 |
| VOID hardware vs NVIDIA comparison | no VOID hardware | docs/14 |
| Energy per token (RAPL / board sensors) | no energy counters exposed in this VM | docs/PHASE14 |
| RTL on an FPGA: place & route, timing closure, on-board run | no FPGA board, no vendor tools | docs/HARDWARE_DESIGN.md |
| Kimi K3.1 Pro: a local copy of the checkpoint and a regression-time run (the whole model DID run on CPU with real weights streamed by HTTP range reads: 2574 s for the first token, 849-947 s per decode token; results/kimi_k31/, not part of this suite run) | checkpoint (1,560 GB) not stored here (no >=1.6 TB storage); streaming needs the network | docs/VOID_ZERO_KIMI_K3_1_EXECUTION_REPORT.md |

Synthetic fixtures (`tests/test_void_tiny.py`, fake `nvidia-smi` in `tests/test_nvidia_harness.py`) test the software in isolation; they never replace the full-model or hardware acceptance tests.
`tests/test_external.py` needs root and loop devices (simulated volume).
