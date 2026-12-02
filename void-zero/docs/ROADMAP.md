# VOID ZERO — Roadmap (after Phase 17)

**Superseded by docs/FINAL_ROADMAP.md (final audit).** Step 1 below (on-tile epilogue) is done.

Historical roadmaps: docs/05, docs/10, docs/PHASE15_ROADMAP_UPDATE.md (kept). Each step has a gate that is decided by
measurement (PASS/FAIL), never by assumption. Steps that need things this environment does not have are marked with
the dependency; no hardware has been bought or ordered.

| # | Step | Needs | Gate |
|---|---|---|---|
| 1 | On-tile epilogue in RTL (scales, zero points, group reduction → one value per row) | none (this machine) | bit-exact vs the AMX-style epilogue order; result traffic ÷ groups |
| 2 | Q8 lane + vector unit (NORM / MAP / ROPE) in RTL; whole `VQMV`+`VDSP` of one expert in HDL simulation | none | outputs vs engine within the documented float tolerance |
| 3 | Verilator-based cycle simulation of the cluster driven by real VZX traces (replace the analytic tile model for the RTL preset) | none | simulator vs RTL cycle error stated |
| 4 | Verify FPGA board data from vendor documentation | network access to vendor sites | every UNVERIFIED entry of docs/PHASE12 replaced |
| 5 | FPGA implementation of the tile (vendor tools, place & route, timing) and a `VZ_BK_FPGA` backend for `VQMV` | an HBM FPGA board + vendor tools (user decision) | bit-exact on the board; measured tok/s and bytes/token |
| 6 | Calibrate simulator FPGA preset with step 5 | step 5 | simulated vs measured error ≤ 20% or the model is changed |
| 7 | NVIDIA comparison with `tools/vz_nvidia_bench.py` | NVIDIA GPU machine | preflight READY, ≥ 5 warm runs, energy |
| 8 | VOID hardware vs NVIDIA, levels 1–5 (docs/14) | steps 5 and 7 | docs/14 rules |
| 9 | 5 TB external SSD acceptance | the physical SSD + path approval | docs/10C list |
| 10 | Further 4-bit quality: per-group clipping search with the AWQ statistics, GPTQ-style error feedback, or a non-uniform 4-bit codebook | none | ppl gap to Q8 halved without changing the kernel cost |
| 11 | New architectures (adapter + VOID LANG program each), MXFP4 import, sparse-attention instruction | the checkpoints (e.g. the requested "Kimi K3.1 Pro") | docs/MODEL_SUPPORT.md acceptance test |
| 12 | Coverage-guided fuzzing (libFuzzer) and ThreadSanitizer audit | none | 0 crashes in 10⁶ executions; 0 TSan reports |
