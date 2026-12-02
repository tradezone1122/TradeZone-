# VOID ZERO — Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Illegal instruction` when loading the library | built with `-march=native` on a CPU with AVX-512 VNNI, run on one without | rebuild on the target machine; a non-AVX-512 path does not exist (NOT IMPLEMENTED) |
| `vz_llm: invalid VZM header (...)` / `invalid VZM tensor table (...)` | malformed, truncated or foreign file (phase-17 validation) | re-create the file with `tools/vz_import.py`; check free disk space during conversion |
| `invalid VZX header` / `instruction N: ...` | program does not match the ISA rules (docs/ISA_SPEC.md §4) or was compiled for another model | recompile with `voidc --model <the VZM you load>` |
| `vz_rt_run failed (-1): bad T/pos` | T = 0, T > max_t, pos < 0 or pos + T > max_seq | raise `max_t` / `max_seq` when loading the runtime |
| `vz_llm_forward failed (-2)` | a token id outside the vocabulary | check the tokenizer |
| `cannot allocate RAM for the whole model (use stream mode)` | RAM mode needs the whole file in memory | `MODE_STREAM` + `set_plan`, or a memory limit (`set_mem_limit`) |
| forward refused with a memory-limit reason | the engine refuses (does not attempt) allocations over its limit | raise the limit, reduce `max_seq` / KV reservation, use INT8 KV |
| results differ slightly between runs with `VZ_AMX=1` and without | AMX path is not bit-identical (documented) | unset `VZ_AMX` for Exact Mode |
| `vz_rt_set_backend` returns −2 for FPGA | no FPGA device: the backend is declared but unavailable | expected; use CPU or NDP (emulation) |
| NVIDIA harness reports BLOCKED | no GPU / driver / CUDA build | expected on this machine; run on a GPU machine (docs/PHASE13) |
| `test_external` SKIPPED | needs root and loop devices | run as root on a machine that allows loop devices |
| Yosys killed while synthesising `vz_cluster` | > 15 GB RAM | `rtl/synth.sh` synthesises the blocks separately |
| benchmark numbers vary a lot | other processes, CPU frequency, page cache | use `vz_repro` (≥ 5 runs, manifest) and an idle machine; never `drop_caches` without approval |
