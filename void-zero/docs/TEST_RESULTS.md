# TEST RESULTS (2026-12-02T16:29:45)

Produced by `python3 tools/run_tests.py`. Errors are counted as FAIL; SKIPPED is never counted as PASS.

| Suite | PASS | FAIL | SKIPPED | Time |
|---|---|---|---|---|
| test_external | 11 | 0 | 0 | 11 s |
| test_ndp | 6 | 0 | 0 | 60 s |
| test_nvidia_harness | 5 | 0 | 0 | 19 s |
| test_storage_safety | 18 | 0 | 0 | 3 s |
| test_void_dense | 6 | 0 | 0 | 77 s |
| test_void_isa | 7 | 0 | 0 | 6 s |
| test_void_kv | 5 | 0 | 0 | 22 s |
| test_void_model | 5 | 0 | 0 | 55 s |
| test_void_moe | 6 | 0 | 0 | 20 s |
| test_void_parallel | 1 | 0 | 0 | 61 s |
| test_void_prefetch | 5 | 0 | 0 | 53 s |
| test_void_sim | 5 | 0 | 0 | 5 s |
| test_void_stream | 9 | 0 | 0 | 70 s |
| test_void_tiny | 1 | 0 | 0 | 1 s |
| test_voidc | 9 | 0 | 0 | 6 s |
| test_vz | 40 | 0 | 0 | 17 s |
| **Total** | **139** | **0** | **0** | |

## Not PASS
- none

## BLOCKED (acceptance tests that need hardware absent from this machine)
| Test | Why blocked | Doc |
|---|---|---|
| Real external SSD (~5 TB) acceptance test | no physical external SSD attached | docs/10C |
| FPGA backend (VZ_BK_FPGA) executing VQMV/VDSP | no FPGA board; vendor specs UNVERIFIED | docs/PHASE12 |
| NVIDIA GPU benchmark (llama.cpp CUDA) | no NVIDIA GPU/driver/CUDA | docs/PHASE13 |
| VOID hardware vs NVIDIA comparison | no VOID hardware | docs/14 |
| Energy per token (RAPL / board sensors) | no energy counters exposed in this VM | docs/PHASE14 |

Synthetic fixtures (`tests/test_void_tiny.py`, fake `nvidia-smi` in `tests/test_nvidia_harness.py`) test the software in isolation; they never replace the full-model or hardware acceptance tests.
`tests/test_external.py` needs root and loop devices (simulated volume).
