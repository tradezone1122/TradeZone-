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
| Icarus Verilog 12, Verilator 5.020, Yosys 0.33 | optional | RTL simulation, lint, synthesis estimates, formal (Yosys SAT); FP32-lane synthesis needs > 13 GB RAM |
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
python3 tools/vz_calib_hess.py --vzm /home/user/models/vzm/olmoe-1b-7b-q8.vzm --out /home/user/models/calib/hess_olmoe.npz   # S7 Gram matrices (~0.9 GB)
python3 tools/vz_import.py /path/OLMoE-1B-7B   /home/user/models/vzm/olmoe-1b-7b-q4gptq.vzm --wtype q4 --override tok_embd=q8 --override lm_head=q8 --gptq-stats /home/user/models/calib/hess_olmoe.npz   # S7 (~1.5 h on 4 vCPU)
```
OLMo: see docs/10A. Token data: `/home/user/models/data/*.npy`.

## 4. Use
```
python3 tools/voidc/voidc.py lang/olmoe.void --entry olmoe -o /tmp/olmoe.vzx --model /home/user/models/vzm/olmoe-1b-7b-q4.vzm
python3 tools/vz_generate.py --hf /path/Qwen2.5-0.5B --vzm /home/user/models/vzm/qwen2.5-0.5b-q4.vzm --prompt "Hello"   # text
python3 tools/vz_serve.py --vzm /home/user/models/vzm/qwen2.5-0.5b-q4.vzm --requests 4 --new 16 --out /tmp/serve.json
python3 tools/vz_serve.py --vzm /home/user/models/vzm/qwen2.5-0.5b-q4.vzm --requests 8 --new 32 --out results/s1/x.json  # sequential vs time-sliced vs batched (S1)
python3 tools/vz_hdl.py tile --epi --epi-mode 2 --stall 25 --rsttest --vzm /home/user/models/vzm/olmoe-1b-7b-q4.vzm --tensor blk.3.wo --rows 128   # pipelined epilogue (H1.1)
python3 tools/vz_hdl.py tile --axi --epi --gap 20 --bp 30 --hold --vzm /home/user/models/vzm/olmoe-1b-7b-q4.vzm --tensor blk.3.wo --rows 128   # AXI wrapper (H1.3)
python3 tools/vz_fpga_mock_report.py   # VZ_BK_FPGA against the MOCK device (software model, NOT hardware) -> results/h1/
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
python3 tests/test_rtl.py             # RTL: lint, lane, fp32, tile, tile EPI 1/2, cluster (+EPI), AXI wrapper, real weights
python3 tests/test_fpga_backend.py    # VZ_BK_FPGA backend against the MOCK device (H1.6)
python3 tests/test_fpga_flow.py       # FPGA flow templates consistent with the RTL (templates are never run here)
scripts/asan_check.sh                 # ASan/UBSan: synthetic, security, session/batching and FPGA-backend tests
rtl/synth.sh                          # synthesis estimates (Yosys)
python3 tests/test_rtl_engine.py      # H2-H8: Q8/FP32 lanes, VPU, attention, MoE, VZX-H sequencer, DMA, mesh (HDL-SIM)
rtl/synth_h2h9.sh                     # H2-H9 SYNTH-EST (Yosys synth_xilinx; memory-capped)
rtl/formal/run_formal.sh [lanes|lanes-only]   # H9 formal (Yosys SAT k-induction) -> results/h9/
python3 tests/test_e2e_stack.py       # text -> tokenizer -> voidc -> VZX -> runtime -> text (Qwen vs PyTorch, OLMoE), cluster HTTP
python3 tests/test_cluster.py         # S6 multi-process runtime (CPU processes, not devices)
python3 tools/vz_bench.py run --model qwen --threads 1 2 4 --runs 3 --out results/bench/qwen.json   # MEASURED-CPU benchmark
python3 tools/vz_bench.py compare results/bench/a.json results/bench/b.json   # refuses unfair comparisons
python3 tools/vz_final_matrix.py      # regenerate docs/FINAL_FEATURE_MATRIX.md + final_feature_matrix.json
python3 tools/vz_final_opshare.py --out results/final/op_share.json   # per-instruction time share (MEASURED, CPU)
```
Suites that need model files report SKIPPED (never PASS) when the files are absent.

## 6. Package
`scripts/package.sh [out.zip]` archives the committed tree with `git archive`: no model files, no build products,
no untracked files.
