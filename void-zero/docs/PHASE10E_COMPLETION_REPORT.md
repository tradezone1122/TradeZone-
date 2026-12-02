# PHASE 10E — Completion Report (software gaps)

All numbers MEASURED on this VM (4-core Xeon, KVM, 15 GB, no GPU/FPGA/external SSD) unless marked. Raw data:
`results/phase10e/`.

## Task 1 — Predictive expert prefetch in the VOID runtime — **COMPLETE** (commit `dad04d1`)
- **Why an ISA change was needed:** the engine's pre-gating (`pf_issue`) needs the residual stream after each layer; a
  VZX v0 program never exposes "this register is the hidden state after layer l". Guessing it in the runtime would be
  unsafe, so the requirement was made explicit: **VZX v1** adds `VPF layer, x` (a hint). v0 programs are byte-identical
  and still run; `VPF` inside a v0 file is rejected; on a RAM model, without prefetch, or with T≠1 it is a no-op.
- Engine API (no duplicated logic): `vz_llm_prefetch_hint` (= the call `vz_llm_forward` makes) and
  `vz_llm_prefetch_observe` (prediction scoring + table state, = `moe_block`). Uses the existing LRU expert cache and
  prefetch threads; deterministic fallback: a wrong or missing prediction only means a normal synchronous load.
- Language: builtin `prefetch_hint(l, x)`; program `olmoe_pf` (356 instructions) next to `olmoe` (340, v0).
- Tests (`tests/test_void_prefetch.py`, 5): bit-identical logits with prefetch on/off; **prediction counts identical to
  the engine's**; v0/v1 rules.
- Measurement (OLMoE, stream mode, 16 dense layers resident, 12 expert slots/layer, 5 runs each):

| | decode tok/s (median) | expert-cache hit rate | expert bytes/token | wasted prefetch bytes/token | prediction recall / precision | prefetch wait |
|---|---|---|---|---|---|---|
| VOID, prefetch off | 5.94 | 37.1% | 140.4 MB | 0 | — | 0 |
| VOID, prefetch on | **7.60 (+28%, ranges distinct)** | 73.8% | 166.7 MB (+19%) | 16.0 MB | 85.5% / 85.5% | 2.45 s per run |
| engine, off / on | 5.68 / 7.11 (+25%) | same | same | same | same | 2.62 s |

## Task 2 — KV cache architecture — **COMPLETE** (commit `ffb8285`)
- The engine's attention loop was moved into one shared function (`attn_core`) used by `vz_llm_forward` and by the new
  `vz_llm_attention`; `vz_llm_kv_write` stores into the engine's paged KV. The runtime selects with
  `vz_rt_set_kv_mode`: 0 = its own contiguous F32 (VZX v0 reference, unchanged default), 1 = engine pages (F32 or INT8 as
  set by `vz_llm_set_kv`, allocated per 64-position page under the memory limit and KV reservation, released by
  `vz_llm_kv_release`).
- Tests (`tests/test_void_kv.py`, 5): F32 pages bit-identical (OLMoE, Qwen/GQA) and no runtime KV allocated; INT8 pages
  identical to the engine's INT8 path and **not** identical to F32 (documented); allocation = written pages only;
  reservation refusal ("KV write refused") then recovery after raising the budget; release and reuse.
- Measurement (`tools/vz_phase10e_kv_bench.py`):

| Model / context | Mode | KV memory | ppl at context | Δppl vs F32 | logits rel. L2 (mean) | top-1 agreement | decode ms/token at context |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B, 4096 | own F32 | 96.8 MB | 19.612 | — | 0 | 1.000 | 63.4 |
| | engine F32 | 97.5 MB | 19.612 | 0 (identical) | 0 | 1.000 | 65.2 |
| | engine INT8 | 25.9 MB | 20.382 | **+3.9%** (+10.8% at 128) | 0.097 | 0.926 | 53.1 |
| OLMoE, 2048 | own F32 | 520 MB | 8.031 | — | 0 | 1.000 | 120.3 |
| | engine F32 | 528 MB | 8.031 | 0 (identical) | 0 | 1.000 | 110.7 |
| | engine INT8 | 136 MB | 8.053 | **+0.28%** | 0.025 | 0.969 | 85.2 |

INT8 KV quality is **model-dependent**: acceptable for OLMoE, clearly degraded for Qwen2.5 (per-head INT8 scales vs
Qwen's K value range). F32 remains the exact reference mode.

## Task 3 — External SSD software hardening — **COMPLETE in software; physical 5 TB test BLOCKED** (commit `a22473a`)
- Bug fixed: `max_files` only left the current directory; the traversal now stops (`truncated`, `dirs_visited` recorded).
- Integrity levels kept distinct: **meta** (size, mtime, header/table/JSON hash — does not read weights), **sampled**
  (+64 fixed 4 KiB blocks), **full** (`verify`, every tensor checksum — the only complete content check).
- Disconnection is now classified by probing the file (exists? first/last 4 KiB readable with O_DIRECT?), not by
  error-message text.
- Tests (`tests/test_external.py`, 11 on a simulated loop-device volume): large-directory limit; mtime-only change
  (treated as changed); weight change inside a sampled block (meta misses, sampled catches); weight change outside the
  samples (sampled misses, full verify catches); size change; corruption; interrupted reads retried; I/O error on a
  reachable file not misreported as a disconnection; unmount/remount detected with the same volume id; read-only
  indexing; execute-in-place; disconnect → resume identical; changed file refused.
