# VOID ZERO — API Reference

## 1. C library `build/libvoidzero.so`
Headers: `src/vz_llm.h` (engine, kernels), `src/vz_rt.h` (VOID ISA runtime), `src/vz_ndp.h` (NDP emulation).
All functions return 0 / a valid pointer on success and a negative code / NULL on error; `vz_llm_last_error`,
`vz_rt_error(NULL)` and `vz_ndp_error` give the reason. Inputs (files, ids, positions) are validated
(docs/SECURITY_AUDIT.md).

### Engine (`vz_llm.h`)
| Group | Functions |
|---|---|
| open / close | `vz_llm_open(path, mode, max_seq, io_threads, ring)`, `vz_llm_open_ex(…, lazy)`, `vz_llm_close`, `vz_llm_header` |
| inference | `vz_llm_forward(m, tokens, T, pos, logits, all_logits)`, `vz_sample(logits, n, temperature, top_p, rng)` |
| memory planning (stream mode) | `vz_llm_set_plan(dense_resident[L], expert_slots[L], embd_resident)`, `vz_llm_preload`, `vz_llm_resize_experts`, `vz_llm_set_expert_cache`, `vz_llm_layer_bytes`, `vz_llm_layer_stats` |
| prefetch | `vz_llm_set_prefetch(mode, lookahead, topn, threads, table)`, `vz_llm_prefetch_hint`, `vz_llm_prefetch_observe` |
| memory safety | `vz_llm_set_mem_limit(bytes)`, `vz_llm_engine_mem`, `vz_llm_set_kv_reserve(positions)` |
| KV cache | `vz_llm_set_kv(type 0 F32 / 1 INT8, page)`, `vz_llm_kv_release(keep)`, `vz_llm_kv_write`, `vz_llm_attention` |
| LM head | `vz_llm_set_head_mode(mode, hot_ids, n_hot, topk)`, `vz_llm_head_stats` |
| integrity | `vz_llm_verify`, `vz_llm_verify_resident`, `vzm_checksum`, `vz_llm_inject_fault` (tests) |
| monitoring | `vz_llm_stats`, `vz_llm_reset_stats`, `vz_llm_monitor`, `vz_llm_monitor_reset`, `vz_llm_trace_enable/read` |
| runtime support | `vz_llm_tensor`, `vz_llm_tensor_index/layer/at`, `vz_llm_global_tensor`, `vz_llm_layer_acquire/release`, `vz_llm_experts_acquire`, `vz_llm_expert_tensors`, `vz_llm_embed_rows`, `vz_llm_stream_resync`, `vz_llm_expert_chunk`, `vz_llm_expert_extent` |
| hooks | `vz_llm_set_dump(fn, user)` (activation dump points: attn_norm, attn_ctx, ffn_in, mlp_h, exp_x, exp_h, final_norm …), `vz_llm_set_expert_offload`, `vz_llm_offload_stats`, `vz_llm_set_expert_parallel` |
| kernels | `vz_matmul`, `vz_matmul_blob`, `vz_amx_active`, `vz_rmsnorm`, `vz_layernorm_noaffine`, `vz_rope`, `vz_dequant_row` |
Modes: `VZ_MODE_RAM` (whole file in RAM) and `VZ_MODE_STREAM` (O_DIRECT streaming with residency plan).
Environment: `VZ_AMX=1` (opt-in AMX prefill, not bit-identical), `VZ_EXPERT_PAR=0` (serial experts),
`VZ_RT_PAR_T` (runtime element-wise parallel threshold), `VZ_LIB_PATH` (Python: alternative library, e.g. ASan).

### Runtime (`vz_rt.h`)
`vz_rt_load(path, model, max_t, max_seq)`, `vz_rt_run(rt, tokens, T, pos, out_all, out)`, `vz_rt_set_input`,
`vz_rt_get`, `vz_rt_set_backend(rt, VZ_BK_CPU|VZ_BK_NDP|VZ_BK_FPGA, ndp, par)`, `vz_rt_set_kv_mode(rt, engine_kv)`,
`vz_rt_backend_info`, `vz_rt_trace_enable/read` (88-byte `vz_trace_rec`), `vz_rt_stats` (32 doubles, layout in the
header), `vz_rt_reset_stats`, `vz_rt_close`, `vz_rt_error`.

### NDP emulation (`vz_ndp.h`)
`vz_ndp_open(device_bin, vzm, units, max_t, timeout_ms)`, `vz_ndp_stats`, `vz_ndp_error`, `vz_ndp_close`,
test helpers `vz_ndp_inject_fault`, `vz_ndp_kill_device`. The device is a separate process on the same CPU.

## 2. Python (`tools/vz_lib.py`, ctypes)
```python
import vz_lib
m = vz_lib.Model("olmoe-1b-7b-q4.vzm", mode=vz_lib.MODE_STREAM, max_seq=2048)   # or MODE_RAM
logits = m.forward(token_ids, pos=0)                   # last position; all_logits=True for every position
m.set_plan(dense_resident, expert_slots, embd_resident); m.set_prefetch(1, lookahead=1, topn=8)
m.set_kv(kv_type=1, page=64); m.set_mem_limit(nbytes); m.verify()
rt = vz_lib.Runtime("olmoe.vzx", m, max_t=256, max_seq=2048)                    # VOID ISA program
out = rt.run(token_ids, pos=0); rt.set_backend("cpu"|"ndp"|"fpga", ndp=None, par=True); rt.trace_enable(n)
```
Errors raise `RuntimeError` with the library's reason.

## 3. Command-line tools (selection)
| Tool | Purpose |
|---|---|
| `tools/vz_import.py SRC OUT.vzm --wtype q4|q8|f32 [--override name=q8] [--awq-stats stats.npz]` | convert a Hugging Face checkpoint (Qwen2, OLMo, OLMoE) to VZM; `--awq-stats` = activation-aware Q4 |
| `tools/vz_calib_awq.py --vzm M --out stats.npz` | activation statistics for `--awq-stats` |
| `tools/voidc/voidc.py prog.void -o prog.vzx [--model M] [--entry E]` | VOID LANG compiler |
| `tools/vz_generate.py` | text generation |
| `tools/vz_external.py detect|index|verify` | external storage (detection, index, fingerprints) |
| `tools/void_sim/run_programs.py`, `sweep.py`, `placement.py` | cycle-aware simulator (SIMULATED results) |
| `tools/vz_hdl.py tile|cluster|random` | RTL verification / HDL-simulation backend path |
| `tools/vz_fuzz.py --target vzx|vzm` | loader fuzzing |
| `tools/vz_nvidia_bench.py` | NVIDIA comparison harness (preflight; refuses to run without a GPU) |
| `tools/vz_repro.py` | manifests and statistics for benchmarks |
| `tools/run_tests.py --json J --md M` | full classified regression |
