# VOID ZERO — FINAL TEST RESULTS

SKIPPED is never counted as PASS; BLOCKED items are not tests and are listed separately.

## 1. Regression suite

Run: 2026-12-03T08:44:23 on this VM (4 vCPU, Intel(R) Xeon(R) Processor @ 2.30GHz, no GPU, no FPGA), on the final code of the master-directive
session (H1.1–H1.6, S1, S3, S8). Command: `scripts/test.sh`. Raw: `results/final/test_results.json`, log
`results/final/regression.log`.

**207 PASS · 0 FAIL · 0 SKIPPED** (25 suites); 7 hardware / external acceptance tests BLOCKED.

| Suite | PASS | FAIL | SKIPPED | seconds |
|---|---|---|---|---|
| test_amx | 3 | 0 | 0 | 11 |
| test_external | 11 | 0 | 0 | 19 |
| test_fpga_backend | 12 | 0 | 0 | 6 |
| test_fpga_flow | 3 | 0 | 0 | 0 |
| test_mxfp4 | 7 | 0 | 0 | 0 |
| test_ndp | 6 | 0 | 0 | 43 |
| test_nvidia_harness | 5 | 0 | 0 | 129 |
| test_quant_awq | 5 | 0 | 0 | 0 |
| test_rtl | 13 | 0 | 0 | 192 |
| test_security | 10 | 0 | 0 | 19 |
| test_serve | 7 | 0 | 0 | 4 |
| test_storage_safety | 21 | 0 | 0 | 2 |
| test_threads_tiny | 3 | 0 | 0 | 1 |
| test_void_dense | 6 | 0 | 0 | 239 |
| test_void_isa | 7 | 0 | 0 | 3 |
| test_void_kv | 5 | 0 | 0 | 16 |
| test_void_model | 5 | 0 | 0 | 42 |
| test_void_moe | 6 | 0 | 0 | 15 |
| test_void_parallel | 1 | 0 | 0 | 54 |
| test_void_prefetch | 5 | 0 | 0 | 38 |
| test_void_sim | 7 | 0 | 0 | 7 |
| test_void_stream | 9 | 0 | 0 | 50 |
| test_void_tiny | 1 | 0 | 0 | 0 |
| test_voidc | 9 | 0 | 0 | 2 |
| test_vz | 40 | 0 | 0 | 66 |

## 2. BLOCKED acceptance tests (cannot run here)

| Test | Reason | Reference |
|---|---|---|
| Real external SSD (~5 TB) acceptance test | no physical external SSD attached | docs/10C |
| FPGA backend (VZ_BK_FPGA) on a REAL board (test_fpga_backend against hardware, measured cycles/row, H1.7) | no FPGA board / driver; only the MOCK software model runs here | docs/H1_BOARD_REQUIREMENTS.md |
| NVIDIA GPU benchmark (llama.cpp CUDA) | no NVIDIA GPU/driver/CUDA | docs/PHASE13 |
| VOID hardware vs NVIDIA comparison | no VOID hardware | docs/14 |
| Energy per token (RAPL / board sensors) | no energy counters exposed in this VM | docs/PHASE14 |
| RTL on an FPGA: place & route, timing closure, on-board run | no FPGA board, no vendor tools | docs/HARDWARE_DESIGN.md |
| Kimi K3.1 Pro model support acceptance | no checkpoint / config / tokenizer available | docs/MODEL_SUPPORT.md |

## 2a. Master-directive verification runs (outside the unit suites)

| Check | Result | Label | Raw |
|---|---|---|---|
| batched decoding, 8 requests × 32 tokens | Qwen 87–91 vs 40 tok/s sequential, OLMo 31 vs 17, OLMoE 26 vs 19; identical to running alone | MEASURED (CPU, earlier host) | results/s1/ |
| MXFP4 kernel vs Q4G64 / Q8G64 / F32 | 1.27–1.4× slower than Q4G64 at T = 1, 1.25–1.3× at T = 8 | MEASURED (CPU, earlier host) | results/s3/kernel_speed.json |
| libFuzzer VZM loader | 10⁶ executions, 0 crashes | MEASURED | results/s8/fuzz_vzm.log |
| libFuzzer VZX loader | 3 defects found and fixed; final pass 10⁶ executions, 0 crashes | MEASURED | results/s8/fuzz_vzx*.log, fuzz_cases/ |
| ThreadSanitizer | 1 race found and fixed; then 0 races on 5 suites; test_void_stream / test_void_prefetch KILLED by memory under TSan | MEASURED | results/s8/tsan_*.log |
| ASan/UBSan (scripts/asan_check.sh suites + mxfp4 + threads) | no report | MEASURED | — |
| HDL: EPI = 2 tile, AXI wrapper, cluster EPI = 2 | bit-exact on real OLMoE matrices (see docs/HARDWARE_DESIGN.md §6a) | HDL SIMULATION | results/h1/hdl/ |
| VZ_BK_FPGA against the MOCK device | greedy tokens identical (Qwen, OLMo, OLMoE), 0 fallbacks after injected faults | MOCK (software model, NOT hardware) | results/h1/fpga_mock_report.json |

## 3. Additional verification runs (final audit)

| Check | Result | Label | Raw |
|---|---|---|---|
| fp32 unit vs numpy (RNE + FTZ) | 14060/14060 bit-exact (+ 14 082/14 082 over the full exponent range) | HDL SIMULATION | results/final/hdl/fp32_unit_seed1.json |
| tile EPI = 1, random 53 × 25 | 53/53 rows bit-exact, 354 cycles (ideal 350), error tests 10/10 | HDL SIMULATION | results/final/hdl/epi_random_53x25.json |
| tile EPI = 1, OLMoE `blk.3.wq` rows 0–127 | 128/128 rows bit-exact; 1028 cycles (ideal 1024); vs engine rel. L2 1.8e-07; 4096 → 128 result words | HDL SIMULATION | results/final/hdl/epi_blk.3.wq.json |
| tile EPI = 1, OLMoE `blk.3.wo` rows 0–127 | 128/128 rows bit-exact; 1028 cycles (ideal 1024); vs engine rel. L2 4.3e-07; 4096 → 128 result words | HDL SIMULATION | results/final/hdl/epi_blk.3.wo.json |
| multi-request scheduler, Qwen2.5-0.5B, 4 requests × 16 tokens | identical to running alone: True; sequential 1.82 s vs interleaved 1.76 s (no batching → no throughput gain expected) | MEASURED (CPU) | results/final/serve_qwen_final.json |
| share of decode time in `VQMV` (+ expert `VDSP`) | qwen2.5-0.5b-q4: 94.8%; olmo-1b-q4mix: 94.9%; olmoe-1b-7b-q4: 96.1% | MEASURED (CPU) | results/final/op_share.json |
| ASan/UBSan: tests/test_serve.py | OK (no sanitizer report) | MEASURED | results/final/asan_serve.log |
| reproducible build (two clean builds) | identical SHA-256 | MEASURED | results/final/build_hashes.txt |
| synthesis estimates (Yosys) | epilogue lane, EPI = 1 tile | ESTIMATE (no timing) | results/final/hdl/synth_*.txt |

## 4. Reproduce
```
scripts/build.sh && scripts/test.sh
python3 tests/test_rtl.py
python3 tools/vz_hdl.py fp --rows 50 --seed 1
python3 tools/vz_hdl.py tile --epi --vzm /home/user/models/vzm/olmoe-1b-7b-q4.vzm --tensor blk.3.wo --rows 128
python3 tools/vz_serve.py --vzm /home/user/models/vzm/qwen2.5-0.5b-q4.vzm --requests 4 --new 16 --out results/final/serve_qwen_final.json
python3 tools/vz_final_opshare.py --out results/final/op_share.json
scripts/asan_check.sh
```
