# VOID ZERO — Installation Guide

VOID ZERO is a research code base, not a packaged product: there is no installer and no GUI (by design).

1. Clone the repository and enter `void-zero/`.
2. Install the toolchain: `apt install build-essential python3 python3-numpy` (plus `pip install safetensors torch`
   for importing checkpoints, `pip install llama-cpp-python` for GGUF comparisons, `apt install iverilog verilator
   yosys` for the RTL).
3. `scripts/check_env.sh` — confirm the CPU has AVX-512 VNNI (required by the default `-march=native` kernels).
4. `scripts/build.sh`.
5. Convert a model (docs/BUILD_GUIDE.md §Models) or run the synthetic tests only (`python3 tests/test_void_tiny.py`).
6. Use it: `python3 tools/vz_generate.py ...` or the Python API (docs/API_REFERENCE.md).

Library location: `build/libvoidzero.so`; the Python binding finds it relative to `tools/` (override with
`VZ_LIB_PATH`). Nothing is installed system-wide.

External storage: `tools/vz_external.py detect` lists external volumes; the tools never write outside their own work
directory and never drop the system page cache without approval (docs/10C, docs/08_1).
