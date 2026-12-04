# TEST RESULTS (2026-12-04T00:08:03)

Produced by `python3 tools/run_tests.py`. Errors are counted as FAIL; SKIPPED is never counted as PASS.

| Suite | PASS | FAIL | SKIPPED | Time |
|---|---|---|---|---|
| test_amx | 3 | 0 | 0 | 18 s |
| test_bench | 8 | 0 | 0 | 0 s |
| test_cluster | 7 | 0 | 0 | 31 s |
| test_e2e_hw_path | 1 | 0 | 0 | 261 s |
| test_e2e_stack | 3 | 0 | 0 | 992 s |
| test_external | 11 | 0 | 0 | 157 s |
| test_fpga_backend | 12 | 0 | 0 | 261 s |
| test_fpga_flow | 3 | 0 | 0 | 0 s |
| test_h1_recal | 2 | 0 | 0 | 20 s |
| test_kimi_adapter | 9 | 0 | 0 | 12 s |
| test_kimi_ops | 7 | 0 | 0 | 0 s |
| test_mxfp4 | 7 | 0 | 0 | 1 s |
| test_ndp | 6 | 0 | 0 | 386 s |
| test_nvidia_harness | 5 | 0 | 0 | 131 s |
| test_ops2 | 17 | 0 | 0 | 0 s |
| test_quant_awq | 5 | 0 | 0 | 0 s |
| test_quant_gptq | 4 | 0 | 0 | 3 s |
| test_rtl | 13 | 0 | 0 | 233 s |
| test_rtl_a5 | 6 | 0 | 0 | 150 s |
| test_rtl_dma_mo | 2 | 0 | 0 | 3 s |
| test_rtl_engine | 11 | 0 | 0 | 11 s |
| test_rtl_fmt | 2 | 0 | 0 | 1 s |
| test_rtl_fmul | 1 | 0 | 0 | 1 s |
| test_rtl_mesh_vc | 2 | 0 | 0 | 73 s |
| test_rtl_mx_lane | 1 | 0 | 0 | 2 s |
| test_rtl_noc_vc | 2 | 0 | 0 | 6 s |
| test_rtl_simd | 8 | 0 | 0 | 58 s |
| test_rtl_topk | 4 | 0 | 0 | 20 s |
| test_security | 10 | 0 | 0 | 37 s |
| test_serve | 7 | 0 | 0 | 182 s |
| test_storage_safety | 21 | 0 | 0 | 3 s |
| test_threads_tiny | 3 | 0 | 0 | 5 s |
| test_void_dense | 6 | 0 | 0 | 557 s |
| test_void_isa | 7 | 0 | 0 | 2 s |
| test_void_kv | 5 | 0 | 0 | 16 s |
| test_void_model | 5 | 0 | 0 | 43 s |
| test_void_moe | 6 | 0 | 0 | 15 s |
| test_void_parallel | 1 | 0 | 0 | 54 s |
| test_void_prefetch | 5 | 0 | 0 | 40 s |
| test_void_sim | 10 | 0 | 0 | 8 s |
| test_void_stream | 9 | 0 | 0 | 55 s |
| test_void_tiny | 1 | 0 | 0 | 1 s |
| test_voidc | 9 | 0 | 0 | 3 s |
| test_vz | 40 | 0 | 0 | 8 s |
| **Total** | **307** | **0** | **0** | |

## Not PASS
- none

## BLOCKED (acceptance tests that need hardware absent from this machine)
| Test | Why blocked | Doc |
|---|---|---|
| Real external SSD (~5 TB) acceptance test | no physical external SSD attached | docs/10C |
| FPGA backend (VZ_BK_FPGA) on a REAL board (test_fpga_backend against hardware, measured cycles/row, H1.7) | no FPGA board / driver; only the MOCK software model runs here | docs/H1_BOARD_REQUIREMENTS.md |
| NVIDIA GPU benchmark (llama.cpp CUDA) | no NVIDIA GPU/driver/CUDA | docs/PHASE13 |
| VOID hardware vs NVIDIA comparison | no VOID hardware | docs/14 |
| Energy per token (RAPL / board sensors) | no energy counters exposed in this VM | docs/PHASE14 |
| RTL on an FPGA: place & route, timing closure, on-board run | no FPGA board, no vendor tools | docs/HARDWARE_DESIGN.md |
| Kimi K3.1 Pro model execution (adapter itself is tested: test_kimi_adapter) | checkpoint (1,560 GB) not available here and no >=1.6 TB storage | docs/S5_KIMI_ADAPTER.md |

Synthetic fixtures (`tests/test_void_tiny.py`, fake `nvidia-smi` in `tests/test_nvidia_harness.py`) test the software in isolation; they never replace the full-model or hardware acceptance tests.
`tests/test_external.py` needs root and loop devices (simulated volume).
