# TEST RESULTS (2026-12-04T17:59:55)

Produced by `python3 tools/run_tests.py`. Errors are counted as FAIL; SKIPPED is never counted as PASS.

| Suite | PASS | FAIL | SKIPPED | Time |
|---|---|---|---|---|
| test_bench | 8 | 0 | 0 | 0 s |
| test_e2e_hw_path | 1 | 0 | 0 | 240 s |
| test_fpga_backend | 12 | 0 | 0 | 164 s |
| test_fpga_board_engine2 | 4 | 0 | 0 | 126 s |
| test_fpga_flow | 3 | 0 | 0 | 0 s |
| test_full_model_engine | 0 | 1 | 0 | 5369 s |
| test_h1_recal | 2 | 0 | 0 | 25 s |
| test_multi_engine_e2e | 4 | 0 | 0 | 3325 s |
| test_multi_engine_full_model | 1 | 0 | 0 | 2442 s |
| test_rtl | 13 | 0 | 0 | 233 s |
| test_rtl_a2_stream | 2 | 0 | 0 | 35 s |
| test_rtl_a5 | 9 | 0 | 0 | 302 s |
| test_rtl_dma_mo | 2 | 0 | 0 | 2 s |
| test_rtl_dma_w | 3 | 0 | 0 | 174 s |
| test_rtl_engine | 11 | 0 | 0 | 12 s |
| test_rtl_fmt | 2 | 0 | 0 | 1 s |
| test_rtl_fmul | 1 | 0 | 0 | 1 s |
| test_rtl_mesh_host_axil | 2 | 0 | 0 | 79 s |
| test_rtl_mesh_vc | 2 | 0 | 0 | 81 s |
| test_rtl_multi_engine | 3 | 0 | 0 | 108 s |
| test_rtl_multi_engine_r2 | 4 | 0 | 0 | 184 s |
| test_rtl_mx_lane | 1 | 0 | 0 | 2 s |
| test_rtl_noc_vc | 2 | 0 | 0 | 7 s |
| test_rtl_simd | 10 | 0 | 0 | 72 s |
| test_rtl_topk | 8 | 0 | 0 | 40 s |
| test_threads_tiny | 3 | 0 | 0 | 3 s |
| test_void_sim | 10 | 0 | 0 | 20 s |
| test_vzxh_clip | 5 | 0 | 0 | 24 s |
| **Total** | **128** | **1** | **0** | |

## Not PASS
- **FAIL** `test_full_model_engine`: suite crashed: 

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
