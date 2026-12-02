# VOID ZERO — Security Audit (Phase 17)

Scope: the native library `build/libvoidzero.so` (`src/vz_llm.c` VZM engine, `src/vz_rt.c` VZX runtime,
`src/vz_qgemm.c` kernels, `src/vz_ndp.c` NDP backend), its Python binding and tools. Threat model: **model files (VZM)
and programs (VZX) are untrusted input**, as are API arguments (token ids, positions, lengths). The target property:
*invalid input is rejected with an error; it never crashes the process, never reads or writes out of bounds.*

## 1. Method
1. **Fuzzing** (`tools/vz_fuzz.py`): a valid file (tiny synthetic Qwen2 model + `lang/qwen2.void` compiled against it)
   is mutated: truncation (15%), targeted overwrite of one header / register / weight / instruction / tensor-table
   field with boundary values (0, 1, 0xFF, 0xFFFF, 0x7FFFFFFF, 0xFFFFFFFF, random) (40%), random bit and byte flips
   (45%). Each mutant is loaded and executed for one step **in a child process**; outcome = REJECTED / RAN / CRASH
   (signal) / HANG (60 s).
2. **Hand-made malicious inputs** (`tests/test_security.py`): every header word set to 0xFFFFFFFF / 0x7FFFFFFF,
   truncations, bad opcodes, out-of-range registers / weights / expert references / KV layers, wrong RoPE and attention
   geometry, missing `END`, malformed VZM geometry.
3. **AddressSanitizer + UBSan** build (`make asan`, `scripts/asan_check.sh`): the synthetic fixture tests and the
   whole security suite, including a fresh fuzz run and all saved crash inputs, under ASan/UBSan.
4. **Code review** of the loaders and of every interpreter instruction for assumptions on input data.

## 2. Findings (before the fix) — all MEASURED
| Target | Mutants | REJECTED | RAN | CRASH | Raw data |
|---|---|---|---|---|---|
| VZX loader / runtime | 300 (seed 1) | 214 | 79 | **7** (5 × SIGSEGV, 2 × SIGABRT double free) | `results/phase17/fuzz_vzx_before.json` |
| VZM loader / engine | 300 (seed 1) | 54 | 239 | **7** (6 × SIGSEGV, 1 × SIGABRT heap corruption) | `results/phase17/fuzz_vzm_before.json` |

Root causes (from the review):
| # | Component | Defect | Severity |
|---|---|---|---|
| S1 | VZX header | counts (`n_regs`, `n_insts`, `n_weights`, `n_str_bytes`) used for `malloc` without bounds; `in_reg`/`out_reg`/`topk` unchecked | high (heap overflow, huge allocation) |
| S2 | VZX registers | dtype, rows kind, column count, fixed rows, name offset unchecked → buffer sizes overflow / mis-sized | high |
| S3 | VZX weights | name / suffix offsets unchecked; the expert-name prefix is used as a **printf format** (format-string injection) | high |
| S4 | VZX instructions | only opcode and register index were checked: weight indexes, expert references outside a region, KV layer (a huge value sized the KV arrays), RoPE / attention / routing geometry, dispatch region bounds, MAP function, operand dtypes and shapes unchecked | high |
| S5 | VZX run | `EMB` / `NORM` / `BIAS` trusted the bound weight to have the register's width | medium (OOB read) |
| S6 | VZM header | `n_layers`, `d_model`, heads, `head_dim`, `vocab`, `d_ff`, MoE geometry, `data_offset` unchecked | high |
| S7 | VZM tensor table | name termination, dtype, rank, shape, offset / size inside the file, size vs shape unchecked | high (OOB read in RAM mode, bad reads in stream mode) |
| S8 | VZM roles | a tensor used as `wq`, an expert matrix, the embedding … was not checked against the shape the architecture needs | high (OOB in kernels) |

## 3. Fixes
* `src/vz_rt.c`: `vz_rt_load` bounds all header counts and requires the file size to equal what the header announces;
  `validate_tables` checks registers and weight entries (incl. the expert-prefix format: exactly one `%d`, no other
  conversion, length limits); `validate_insts`/`check_inst` checks **every** instruction (opcode and version, all
  register operands, dtypes, equal shapes where the operation needs them, weight and expert references, region
  isolation — region code touches only region registers and vice versa —, KV layer < 4096, RoPE heads×dim = columns,
  attention geometry, routing geometry vs `topk`, dispatch set / region bounds, main program terminated by `END`).
  Run-time checks: `EMB` dst width = embedding width, `NORM` / `BIAS` weight is an F32 vector of the register width.
* `src/vz_llm.c`: `validate_header`, `validate_entries` (before any pointer is formed) and `validate_roles` (every
  tensor the engine binds has exactly the shape the architecture requires).
* The checks run once at load; the per-instruction hot path is unchanged (the bit-exact tests are unchanged).

## 4. Results after the fix — MEASURED
| Run | Mutants | REJECTED | RAN | CRASH / HANG |
|---|---|---|---|---|
| VZX seed 1 | 300 | 234 | 66 | **0** |
| VZX seed 2 | 300 | 236 | 64 | **0** |
| VZM seed 1 | 300 | 81 | 219 | **0** |
| VZM seed 2 | 300 | 88 | 212 | **0** |
| all 14 saved crash inputs | 14 | 14 | 0 | **0** |
| `tests/test_security.py` under ASan + UBSan | 9 tests (incl. 80 fresh mutants) | — | — | **0 reports** |

"RAN" mutants changed data that is not structural (weight bytes, scales, norm values, eps …): the program computes
garbage but stays in bounds. Integrity of weight bytes is the job of the FNV-64 checksums (`vz_llm_verify`, stream-mode
reads, `tests/test_void_stream.py` corruption test); they are not verified on every RAM-mode load (cost: one full pass
over the file) — documented, not changed.

API arguments (MEASURED, `test_runtime_rejects_out_of_range_arguments`, `test_engine_rejects_out_of_range_arguments`):
token id ≥ vocab or < 0, position < 0 or beyond `max_seq`, T = 0 or > `max_t` → error code, no crash.

## 5. Not covered / remaining (honest list)
| Item | Status |
|---|---|
| Data races (expert-parallel OpenMP regions, I/O threads, prefetch threads) | NOT AUDITED with ThreadSanitizer (OpenMP needs an instrumented runtime); covered only by determinism tests (bit-identical across 1/2/4 threads) |
| NDP backend IPC (`vz_ndp.c` ↔ `vz_ndp_device`) | the device process is spawned locally from the same build and trusted; a hostile device process is out of scope |
| Compiler (`tools/voidc`) on malicious `.void` source | pure Python: errors are exceptions, no memory-safety risk; not fuzzed |
| `tools/vz_external.py` paths | only paths given by the user are opened; no privilege escalation; loop-device tests need root (simulated volume) |
| Coverage-guided fuzzing (libFuzzer/AFL) | NOT DONE — the mutational fuzzer above is black-box; longer and coverage-guided campaigns are future work |
| Memory exhaustion | header bounds cap allocations (e.g. ≤ 65534 registers, ≤ 4 M instructions); the engine's memory limit (`vz_llm_set_mem_limit`) refuses over-budget plans; a legitimate but huge model still needs RAM / stream mode |

## 6. Reproduce
```
make && make asan
python3 tools/vz_fuzz.py --target vzx --cases 300 --seed 1 --out /tmp/fz_vzx.json
python3 tools/vz_fuzz.py --target vzm --cases 300 --seed 1 --out /tmp/fz_vzm.json
python3 tests/test_security.py
scripts/asan_check.sh
```
