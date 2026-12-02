# PHASE 10E — Repository Audit (before any change)

## 1. Exact repository state
| Item | Value |
|---|---|
| Repository | `tradezone1122/TradeZone-`, folder `void-zero/` |
| Branch | `claude/void-zero-memory-computing-qcfhzy` |
| Commit at audit | `93f79a24dcc19b66f2274c4e4fe78c2b933e9434` (Phase 10 reports) |
| Working tree | clean (no uncommitted changes) |
| Disk | 252 GB, 18 GB free |
| Machine | KVM VM, 4 × Xeon @ 2.1 GHz (AVX-512 VNNI), 15 GB RAM, virtio disk; **no GPU, no FPGA, no external SSD** |
| Toolchain | gcc 13.3.0 (`-O3 -march=native -fopenmp`), Python 3.13.18, numpy 2.5.3, pandas 3.0.5, tokenizers 0.23.3, llama-cpp-python 0.3.38 (CPU build) |

## 2. Models, data, dependencies
| Present | Missing (blocks something) |
|---|---|
| VZM: `olmoe-1b-7b-q4`, `olmo-1b-f32`, `olmo-1b-q4mix`, `qwen2.5-0.5b-q4`, `qwen2.5-0.5b-q4mix`; source HF dirs for OLMoE, OLMo-1B-0724, Qwen2.5-0.5B | GGUF for OLMo-1B and Qwen2.5-0.5B (only the OLMoE GGUF exists) → GPU comparison of those models BLOCKED even with a GPU |
| GGUF: `olmoe-1b-7b-0924-q4_0.gguf` | NVIDIA driver/CUDA, llama.cpp CUDA build → harness BLOCKED |
| Token data: 18 files (OLMoE/OLMo tokenizer sets, `qwen_eval`, `qwen_ppl1024`) | FPGA tools (Vitis/Vivado), UPMEM SDK (host blocked), `www.amd.com` (DNS blocked) |
| `losetup`, `mkfs.ext4`, `mount` (root) for the simulated volume | `dmsetup` (cannot simulate block-level EIO) |

## 3. Test suites at audit (all executed)
| Suite | Tests | Result | Skipped |
|---|---|---|---|
| test_vz | 40 | PASS | 0 |
| test_storage_safety | 18 | PASS | 0 |
| test_ndp | 6 | PASS | 0 |
| test_void_isa | 7 | PASS | 0 |
| test_voidc | 9 | PASS | 0 |
| test_void_moe | 6 | PASS | 0 |
| test_void_model | 5 | PASS | 0 |
| test_void_dense | 6 | PASS | 0 |
| test_void_stream | 9 | PASS | 0 |
| test_external | 6 | PASS (needs root + loop devices) | 0 |
| test_void_parallel | 1 | PASS | 0 |
| **Total** | **113** | **113 PASS** | 0 |

Logs: `results/phase10e/audit/*.txt`. Blocked acceptance tests (not part of the suite): real 5 TB SSD, FPGA backend, NVIDIA comparison.

## 4. Verified completed components (code checked against the reports)
VOID LANG v0 (lexer/parser/types), VOID IR + 4 passes + register allocation, VOID ISA v0 (12 opcodes, VZX v0), C runtime
(`src/vz_rt.c`) with CPU backend, NDP emulated backend for `VDSP`, streaming integration (10B), dense programs (10A),
parallel element-wise instructions (10D), external-storage tool (10C), NVIDIA harness (BLOCKED path only).

## 5. Incomplete components (as reported, confirmed in code)
1. Predictive expert prefetch not available in the VOID runtime (engine has it: `pf_issue` needs the hidden state after
   each layer, which VZX v0 does not expose).
2. Runtime KV: contiguous F32 only, sized `max_seq` per layer at first write; no paging, no INT8, no budget awareness.
3. NVIDIA harness: no preflight beyond `nvidia-smi`; does not verify GPU offload, CUDA build, tokenizer compatibility.
4. No cycle-level model of the proposed hardware (doc 11 is design only).
5. Benchmarks: 2–3 rounds, no manifest (model/dataset hashes, flags), no standard deviation.

## 6. Bugs and technical weaknesses found
| # | Where | Problem |
|---|---|---|
| B1 | `tools/vz_external.py:134` | `max_files` limit only breaks the inner loop; `os.walk` keeps traversing every directory |
| B2 | `vz_external.fingerprint` | covers size, mtime and header/table/JSON only: a change of weight bytes with size and mtime preserved is not detected (full `verify` is required for content integrity) |
| B3 | `ResilientSession.step` | disconnection is classified by substrings of the error message ("I/O", "unavailable") |
| B4 | `src/vz_llm.c:303, 1001, 1207` | `abort()` on ring desync / expert cache too small / oversize embedding row (the runtime prevents the first by its static layer-order check) |
| B5 | engine | streamed (non-resident) layer and expert reads are not checksum-verified per read (only resident loads and `verify`) |
| B6 | `tools/vz_phase9_bench.py ops` | repeats an instruction on one weight → cache-hot timings (documented, not a bug in results) |
| B7 | runtime | `VZ_RT_PAR_T` read once per process (static) |
