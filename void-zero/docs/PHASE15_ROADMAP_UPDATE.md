# PHASE 15 — Roadmap Update

## Done in this round (software, simulation)
Audit → prefetch (VZX v1) → paged/INT8 KV → external-storage hardening → execution trace + cycle-aware simulator +
backend registry → FPGA verification attempt (UNVERIFIED) → NVIDIA harness preflight → reproducibility manifests →
synthetic fixtures + classified regression (139 PASS).

## Next, in order (each with its gate)
| # | Step | Needs | Gate (measured, PASS/FAIL) |
|---|---|---|---|
| 1 | Verify FPGA boards from vendor documentation | allow `www.amd.com`, `docs.amd.com` in the environment network policy | specs replace every UNVERIFIED entry in docs/PHASE12 |
| 2 | RTL of one tile (QMV array + bank interface) + simulation against `vz_matmul` | Verilator / HLS tools | bit-exact on random + real weights |
| 3 | `VZ_BK_FPGA` for `VQMV`, then `VDSP` | an HBM FPGA board (your decision; no purchase made) | docs/PHASE12 §3 acceptance list |
| 4 | Calibrate the simulator's FPGA preset with step 3; re-run the bottleneck sweep | step 3 | simulated vs measured error stated |
| 5 | NVIDIA runs with `tools/vz_nvidia_bench.py` (+ GGUF files for OLMo and Qwen with matching tokenizers) | NVIDIA GPU machine | preflight READY; ≥5 warm runs; energy |
| 6 | VOID hardware vs NVIDIA, levels 1–5 | steps 3 and 5 | docs/14 rules |
| 7 | 5 TB external SSD acceptance | the physical SSD + path approval | docs/10C list |
| 8 | Software: ~~AMX-INT8 kernels~~ (DONE phase 16, opt-in), better 4-bit format (quality gap vs GGUF q4_0; still open), ~~expert placement~~ (DONE phase 16, simulated: stripe experts over all tiles) | none | ppl and tok/s with the reproducibility protocol |
