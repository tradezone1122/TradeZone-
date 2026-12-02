# VOID ZERO — FINAL BUILD AND INSTALLATION GUIDE

Research code base: no installer, no GUI, nothing installed system-wide. **No GPU is needed or used.**

## 1. Requirements
| Need | Version verified | For |
|---|---|---|
| Linux x86-64, gcc with OpenMP, make | gcc 13.3 | `build/libvoidzero.so` and tools |
| CPU with AVX-512 VNNI | Xeon (this VM) | default kernels (`-march=native`); AMX only if present **and** `VZ_AMX=1` |
| Python 3 + numpy | 3.13 / numpy 2.x | compiler, tools, tests |
| safetensors, torch (CPU) | optional | importing Hugging Face checkpoints, reference checks |
| llama-cpp-python | optional | GGUF comparisons only |
| Icarus Verilog 12, Verilator 5.020, Yosys 0.33 | optional | RTL simulation, lint, synthesis estimates |
`scripts/check_env.sh` reports what a machine has (changes nothing).

## 2. Install and build (from a clean clone)
```
git clone https://github.com/tradezone1122/TradeZone- && cd TradeZone-/void-zero
git checkout claude/void-zero-memory-computing-qcfhzy
apt install build-essential python3 python3-numpy          # + iverilog verilator yosys for the RTL (optional)
pip install safetensors torch                               # optional: model import
scripts/check_env.sh
scripts/build.sh                                            # make clean && make -j -> build/
make asan                                                   # optional: ASan/UBSan library in build/asan/
```
Verified in the final audit: 0 compiler warnings (`-Wall -Wextra`); two clean builds give **bit-identical** binaries
(SHA-256 of `libvoidzero.so` and `vz_ndp_device` equal). Binaries are machine-specific because of `-march=native`.

## 3. Models (not in the repository; built locally)
```
python3 tools/vz_import.py /path/Qwen2.5-0.5B  /home/user/models/vzm/qwen2.5-0.5b-q4.vzm --wtype q4
python3 tools/vz_import.py /path/OLMoE-1B-7B   /home/user/models/vzm/olmoe-1b-7b-q4.vzm  --wtype q4 --override tok_embd=q8 --override lm_head=q8
python3 tools/vz_calib_awq.py --vzm /home/user/models/vzm/olmoe-1b-7b-q4.vzm --out results/phase17/awq_stats_olmoe.npz
python3 tools/vz_import.py /path/OLMoE-1B-7B   /home/user/models/vzm/olmoe-1b-7b-q4aw.vzm --wtype q4 --override tok_embd=q8 --override lm_head=q8 --awq-stats results/phase17/awq_stats_olmoe.npz
```
OLMo: see docs/10A. Token data: `/home/user/models/data/*.npy`.

## 4. Use
```
python3 tools/voidc/voidc.py lang/olmoe.void --entry olmoe -o /tmp/olmoe.vzx --model /home/user/models/vzm/olmoe-1b-7b-q4.vzm
python3 tools/vz_generate.py --hf /path/Qwen2.5-0.5B --vzm /home/user/models/vzm/qwen2.5-0.5b-q4.vzm --prompt "Hello"   # text
python3 tools/vz_serve.py --vzm /home/user/models/vzm/qwen2.5-0.5b-q4.vzm --requests 4 --new 16 --out /tmp/serve.json
python3 tools/vz_hdl.py tile --epi --vzm /home/user/models/vzm/olmoe-1b-7b-q4.vzm --tensor blk.3.wo --rows 128   # RTL, HDL SIMULATION
```
Library: `build/libvoidzero.so` (override with `VZ_LIB_PATH`). External storage: `tools/vz_external.py detect`; the
storage tools write only inside their own work directory, keep max(1 GiB, 5 %) free by default (`--free-margin-mb`
states another margin, never below 256 MiB) and never drop the system page cache without `--allow-drop-caches`.

## 5. Test
```
scripts/test.sh                       # full classified regression -> results/final/test_results.json, docs/TEST_RESULTS.md
python3 tests/test_void_tiny.py       # synthetic fixtures only (no model files)
python3 tests/test_serve.py           # KV sessions + scheduler (needs the Qwen VZM)
python3 tests/test_rtl.py             # RTL: lint, lane, fp32, tile, tile EPI, cluster, real weights
scripts/asan_check.sh                 # ASan/UBSan: synthetic, security and session tests
rtl/synth.sh                          # synthesis estimates (Yosys)
python3 tools/vz_final_matrix.py      # regenerate docs/FINAL_FEATURE_MATRIX.md + final_feature_matrix.json
python3 tools/vz_final_opshare.py --out results/final/op_share.json   # per-instruction time share (MEASURED, CPU)
```
Suites that need model files report SKIPPED (never PASS) when the files are absent.

## 6. Package
`scripts/package.sh [out.zip]` archives the committed tree with `git archive`: no model files, no build products,
no untracked files.
