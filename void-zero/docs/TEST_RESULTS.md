# TEST RESULTS (2026-12-02T18:29:23)

Produced by `python3 tools/run_tests.py`. Errors are counted as FAIL; SKIPPED is never counted as PASS.

| Suite | PASS | FAIL | SKIPPED | Time |
|---|---|---|---|---|
| test_amx | 3 | 0 | 0 | 16 s |
| test_external | 11 | 0 | 0 | 11 s |
| test_ndp | 6 | 0 | 0 | 78 s |
| test_nvidia_harness | 5 | 0 | 0 | 66 s |
| test_quant_awq | 5 | 0 | 0 | 0 s |
| test_rtl | 6 | 0 | 0 | 77 s |
| test_security | 9 | 0 | 0 | 19 s |
| test_storage_safety | 12 | 6 | 0 | 121 s |
| test_void_dense | 6 | 0 | 0 | 138 s |
| test_void_isa | 7 | 0 | 0 | 18 s |
| test_void_kv | 5 | 0 | 0 | 26 s |
| test_void_model | 5 | 0 | 0 | 58 s |
| test_void_moe | 6 | 0 | 0 | 31 s |
| test_void_parallel | 1 | 0 | 0 | 61 s |
| test_void_prefetch | 5 | 0 | 0 | 50 s |
| test_void_sim | 7 | 0 | 0 | 8 s |
| test_void_stream | 9 | 0 | 0 | 64 s |
| test_void_tiny | 1 | 0 | 0 | 1 s |
| test_voidc | 9 | 0 | 0 | 2 s |
| test_vz | 40 | 0 | 0 | 66 s |
| **Total** | **158** | **6** | **0** | |

## Not PASS
- **FAIL** `test_storage_safety.TestHwSuiteSafety.test_default_is_dry_run`: -/void-zero/tools/vz_hw_suite.py", line 155, in <module>
    main()
    ~~~~^^
  File "/home/user/TradeZone-/void-zero/tools/vz_hw_suite.py", line 122, in main
    ws.check_space(model_need)
    ~~~~~
- **FAIL** `test_storage_safety.TestHwSuiteSafety.test_execute_storage_only`: Traceback (most recent call last):
  File "/home/user/TradeZone-/void-zero/tests/test_storage_safety.py", line 262, in test_execute_storage_only
    self.assertTrue(os.path.isfile(os.path.join(res, ru
- **FAIL** `test_storage_safety.TestStorageBenchSafety.test_dry_run_writes_nothing`: torage_safety.py", line 84, in test_dry_run_writes_nothing
    p, out = self.bench("--dry-run")
             ~~~~~~~~~~^^^^^^^^^^^^^
  File "/home/user/TradeZone-/void-zero/tests/test_storage_safety.p
- **FAIL** `test_storage_safety.TestStorageBenchSafety.test_full_run_leaves_user_files_and_no_residue`: Traceback (most recent call last):
  File "/home/user/TradeZone-/void-zero/tests/test_storage_safety.py", line 77, in test_full_run_leaves_user_files_and_no_residue
    p, out = self.bench()
         
- **FAIL** `test_storage_safety.TestStorageBenchSafety.test_sigkill_then_cleanup_stale`: Traceback (most recent call last):
  File "/home/user/TradeZone-/void-zero/tests/test_storage_safety.py", line 127, in test_sigkill_then_cleanup_stale
    ws = self._wait_workspace_file()
  File "/hom
- **FAIL** `test_storage_safety.TestStorageBenchSafety.test_sigterm_cleans_up`: Traceback (most recent call last):
  File "/home/user/TradeZone-/void-zero/tests/test_storage_safety.py", line 116, in test_sigterm_cleans_up
    self._wait_workspace_file()
    ~~~~~~~~~~~~~~~~~~~~~~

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

## Phase 17 notes on this run
- **Totals: 158 PASS, 6 FAIL, 0 SKIPPED** (21 suites).
- **All 6 FAIL are in `test_storage_safety` and have one cause:** the storage tools refuse to write unless the
  filesystem has `need + max(1 GiB, 5 % of the filesystem)` free = 12.60 GiB here; this run had **5.90 GiB** free after
  phase 17 created two model files (`olmoe-1b-7b-q8.vzm` 7.4 GB reference, `olmoe-1b-7b-q4aw.vzm` 4.0 GB). Every failure
  message is the tool's own refusal (`not enough free space on /: need 0.02 GiB + 12.60 GiB margin, have 5.90 GiB`) or
  a consequence of it ("benchmark did not start"). The tools and the tests are unchanged since phase 16, where the same
  18 tests passed (docs at commit `7e96284`). The FAILs are kept as FAIL; they are not converted to SKIPPED.
- Remedy (not applied without the owner's approval, because it deletes a model file): remove the re-creatable Q8
  reference (`python3 tools/vz_import.py … --wtype q8` rebuilds it in ~3 min) or run on a machine with ≥ 12.6 GiB free.
  A re-run on tmpfs is not a substitute: the tool correctly refuses `/dev/shm` as a system directory.
- Additional BLOCKED entries since phase 17 (`tools/run_tests.py`): RTL on an FPGA (place & route, timing, on-board run)
  — no board, no vendor tools; "Kimi K3.1 Pro" model support acceptance — no checkpoint / config / tokenizer.
