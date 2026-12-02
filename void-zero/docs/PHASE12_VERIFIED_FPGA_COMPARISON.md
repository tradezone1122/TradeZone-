# PHASE 12 — FPGA Feasibility Verification

## 1. Verification attempt (result: **UNVERIFIED**)
Official manufacturer documentation could not be reached from this environment:

| Host | Result (2026-12-02) |
|---|---|
| www.amd.com, docs.amd.com | `CONNECT tunnel failed, response 403` (environment network policy) |
| www.xilinx.com, docs.xilinx.com, www.intel.com, www.achronix.com | same |

Per the instruction "do not use remembered or guessed specifications; if official information cannot be accessed, mark it
UNVERIFIED", **every board figure below is UNVERIFIED**. They come from general knowledge before this session and are only
placeholders for the decision checklist. No price is given (none could be verified). No hardware was bought or requested.

| Item | AMD Alveo U55C | AMD Alveo V80 | What must be verified |
|---|---|---|---|
| Memory type / capacity | HBM2e, 16 GB (UNVERIFIED) | HBM2e, 32 GB (UNVERIFIED) | datasheet |
| Memory bandwidth | ~460 GB/s (UNVERIFIED) | ~820 GB/s (UNVERIFIED) | datasheet |
| PCIe | Gen3 x16 / Gen4 x8 (UNVERIFIED) | Gen5 (UNVERIFIED) | datasheet |
| Development tools / SDK | Vitis + XRT (UNVERIFIED) | Vivado + AVED (UNVERIFIED) | current tool release notes, licence |
| Linux support | UNVERIFIED | UNVERIFIED | supported distributions / kernels |
| Board availability | UNVERIFIED | UNVERIFIED | distributor stock, production status |
| Cooling | passive, server airflow (UNVERIFIED) | passive (UNVERIFIED) | thermal spec, host chassis |
| Price | not verified | not verified | quote |

To verify from this environment, the hosts `www.amd.com` and `docs.amd.com` must be allowed by the environment's network
policy (your decision).

## 2. Can such a board execute the VOID instruction subset? (analysis from MEASURED/SIMULATED project data)
| Requirement (from this repository) | Value | U55C-class (UNVERIFIED specs) |
|---|---|---|
| OLMoE-1B-7B Q4 weights to keep resident | 4.0 GB (MEASURED file) | fits 16 GB HBM |
| Weight bandwidth needed for X tok/s | 0.72·X GB/s (MEASURED bytes/token) | ~460 GB/s ⇒ ≤ ~640 tok/s upper bound |
| Subset to implement first | `VQMV` (Q4G64×int8), then `VDSP` (SwiGLU region + ordered reduction) | HLS kernels (DESIGN) |
| Host↔card traffic per decode token | ~0.26 MB (MEASURED with the emulated NDP protocol) | negligible vs PCIe |
| SIMULATED decode with a 32-tile, 300 MHz design on ~460 GB/s | 3.7 ms/token OLMoE, 3.5 OLMo, 1.0 Qwen2 (docs/PHASE11, model error vs CPU up to +52%) | — |
| Exactness | integer dot products exact; FP32 scale application must follow the reference order | needs verification in co-simulation |

Conclusion: a 16 GB HBM board is **sufficient in capacity and plausible in bandwidth** to execute `VQMV`/`VDSP` for all
three models; it would **not** out-run an H100 in bandwidth (docs/12 §2). Its role is architecture validation and
energy measurement.

## 3. Recommended minimum viable FPGA prototype (DESIGN)
1. Board: a 16 GB HBM Alveo-class card (U55C-class), chosen **after** verifying availability, tools and price.
2. Kernel 1: `vqmv_q4g64` — weights in HBM in VZM layout, int8 activations, FP32 scales in reference order.
3. Kernel 2: `vdsp_swiglu` — gate/up/silu·mul/down for the dispatched experts + ordered reduction on chip.
4. Backend: `VZ_BK_FPGA` in `src/vz_rt.c` (already declared in the backend registry; currently refuses: no device).
5. Acceptance (all measured, PASS/FAIL): existing `test_void_moe/model/dense` unchanged on the FPGA backend; VQMV
   1024×2048 T=1 ≤ 10 µs; MoE layer ≤ 100 µs; host traffic ≤ 0.3 MB/token; energy/token below the CPU.
6. Calibrate `fpga_hbm_32t` in `tools/void_sim/sim.py` with the measured numbers.

Status: **BLOCKED** (no board; specifications UNVERIFIED).
