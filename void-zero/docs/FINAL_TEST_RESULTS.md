# VOID ZERO — FINAL TEST RESULTS

Run: 2026-12-02T20:12:04 on this VM (4 vCPU Xeon, 15 GB RAM, no GPU, no FPGA). Command: `python3 tools/run_tests.py --json results/final/test_results.json --md docs/TEST_RESULTS.md` (= `scripts/test.sh`). Raw: `results/final/test_results.json`, log `results/final/regression.log`.
SKIPPED is never counted as PASS; BLOCKED items are not tests and are listed separately.

## 1. Regression suite

**175 PASS · 0 FAIL · 0 SKIPPED** (21 suites); 7 hardware / external acceptance tests BLOCKED.

| Suite | PASS | FAIL | SKIPPED | seconds |
|---|---|---|---|---|
| test_amx | 3 | 0 | 0 | 13 |
| test_external | 11 | 0 | 0 | 10 |
| test_ndp | 6 | 0 | 0 | 82 |
| test_nvidia_harness | 5 | 0 | 0 | 36 |
| test_quant_awq | 5 | 0 | 0 | 0 |
| test_rtl | 9 | 0 | 0 | 90 |
| test_security | 9 | 0 | 0 | 18 |
| test_serve | 5 | 0 | 0 | 2 |
| test_storage_safety | 21 | 0 | 0 | 3 |
| test_void_dense | 6 | 0 | 0 | 73 |
| test_void_isa | 7 | 0 | 0 | 8 |
| test_void_kv | 5 | 0 | 0 | 24 |
| test_void_model | 5 | 0 | 0 | 61 |
| test_void_moe | 6 | 0 | 0 | 32 |
| test_void_parallel | 1 | 0 | 0 | 67 |
| test_void_prefetch | 5 | 0 | 0 | 51 |
| test_void_sim | 7 | 0 | 0 | 9 |
| test_void_stream | 9 | 0 | 0 | 62 |
| test_void_tiny | 1 | 0 | 0 | 1 |
| test_voidc | 9 | 0 | 0 | 5 |
| test_vz | 40 | 0 | 0 | 13 |

## 2. BLOCKED acceptance tests (cannot run here)

| Test | Reason | Reference |
|---|---|---|
| Real external SSD (~5 TB) acceptance test | no physical external SSD attached | docs/10C |
| FPGA backend (VZ_BK_FPGA) executing VQMV/VDSP | no FPGA board; vendor specs UNVERIFIED | docs/PHASE12 |
| NVIDIA GPU benchmark (llama.cpp CUDA) | no NVIDIA GPU/driver/CUDA | docs/PHASE13 |
| VOID hardware vs NVIDIA comparison | no VOID hardware | docs/14 |
| Energy per token (RAPL / board sensors) | no energy counters exposed in this VM | docs/PHASE14 |
| RTL on an FPGA: place & route, timing closure, on-board run | no FPGA board, no vendor tools | docs/HARDWARE_DESIGN.md |
| Kimi K3.1 Pro model support acceptance | no checkpoint / config / tokenizer available | docs/MODEL_SUPPORT.md |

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
