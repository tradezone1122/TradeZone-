# VOID ZERO — Build Guide

## Requirements
| Need | Version used | Required for |
|---|---|---|
| Linux x86-64, gcc with OpenMP | gcc (Debian), `-O3 -march=native -fopenmp` | the library (`build/libvoidzero.so`) |
| CPU with AVX-512 VNNI | Xeon in this VM | the quantised kernels (the build uses `-march=native`; AMX is used only if present **and** `VZ_AMX=1`) |
| Python 3 + numpy | 3.13 / numpy 2.5 | tools, compiler, tests |
| safetensors, torch (CPU) | 0.8 / 2.15 | importing Hugging Face checkpoints, reference checks |
| llama-cpp-python | 0.3.38 | GGUF comparisons only |
| Icarus Verilog, Verilator, Yosys | 12 / 5.020 / 0.33 (`apt install iverilog verilator yosys`) | RTL simulation, lint, synthesis estimates only |
`scripts/check_env.sh` prints what the machine has.

## Build
```
cd void-zero
scripts/build.sh            # = make clean && make -j  -> build/libvoidzero.so, vz_ndp_device, vz_bench, vz_stream, vz_compute_bench
make asan                   # optional: AddressSanitizer/UBSan library in build/asan/ (security tests)
```
The build has no network access requirement and no generated sources. Warnings are enabled (`-Wall -Wextra`); the
tree builds without warnings.

## Models (not in the repository)
```
python3 tools/vz_import.py /path/OLMoE-1B-7B  /home/user/models/vzm/olmoe-1b-7b-q4.vzm --wtype q4 --override tok_embd=q8 --override lm_head=q8
python3 tools/vz_import.py /path/Qwen2.5-0.5B /home/user/models/vzm/qwen2.5-0.5b-q4.vzm --wtype q4
python3 tools/vz_import.py /path/OLMo-1B-0724 /home/user/models/vzm/olmo-1b-q4mix.vzm  --wtype q4 ...   # see docs/10A
# activation-aware 4-bit (phase 17):
python3 tools/vz_calib_awq.py --vzm /home/user/models/vzm/olmoe-1b-7b-q4.vzm --out results/phase17/awq_stats_olmoe.npz
python3 tools/vz_import.py /path/OLMoE-1B-7B /home/user/models/vzm/olmoe-1b-7b-q4aw.vzm --wtype q4 --override tok_embd=q8 --override lm_head=q8 --awq-stats results/phase17/awq_stats_olmoe.npz
```
Token data used by the benchmarks lives in `/home/user/models/data/*.npy` (created by earlier phases' tools).

## Compile a VOID LANG program
```
python3 tools/voidc/voidc.py lang/olmoe.void -o /tmp/olmoe.vzx --model /home/user/models/vzm/olmoe-1b-7b-q4.vzm --entry olmoe
```

## Test
```
scripts/test.sh                       # full classified regression -> docs/TEST_RESULTS.md
python3 tests/test_void_tiny.py       # synthetic fixtures only (no model files needed)
python3 tests/test_security.py ; scripts/asan_check.sh
python3 tests/test_rtl.py             # RTL (needs iverilog / verilator)
```

## Package
`scripts/package.sh [out.zip]` archives the committed tree (`git archive`): no model files, no build products, no
untracked files.
