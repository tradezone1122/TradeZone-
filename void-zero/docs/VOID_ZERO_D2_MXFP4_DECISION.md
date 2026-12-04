# Decision D2 — MXFP4 in the engine's compute path (A7)

Status: **open, waiting for the owner's decision.** Nothing below changes the A7 gate in `docs/FINAL_ROADMAP.md`
("bit-exact vs `VZ_DT_MXFP4` CPU kernel"), and no option has been chosen or implemented beyond the work both need.

## 1. The conflict
- `VZ_DT_MXFP4` (`src/vz_qgemm.c` `matmul_mxfp4`) multiplies MXFP4 weights by **fp32 activations** (no activation
  quantisation), with its own AVX-512 summation order.
- The engine's QMV path (Q4 / Q8 today, `rtl/vz_mx_lane.sv` for MX) multiplies by **int8-quantised activations**
  (per 64-group scale, `tools/vz_hdl.py quant_act`) — the integer MAC array is built around that.
- So "bit-exact vs `VZ_DT_MXFP4`" cannot be reached through the int8 MAC. Even an fp32-activation datapath would be
  bit-exact only if it reproduced the CPU kernel's exact float summation order (16-lane block sums, 4 accumulator chains
  by block index mod 4, final tree) — a constraint on the hardware's reduction order, not just on its precision.

## 2. Options

| | (a) int8-activation MX path | (b) fp32-activation MX datapath |
|---|---|---|
| Hardware | `vz_mx_lane` (built, **formally proven** 64/64 positions) + an epilogue with two E8M0 scales per 64-group; reuses the MAC structure and the QMV unit | new fp32 multiply-add lanes for 32-element blocks (E2M1 × fp32), block scaling, and a reduction tree in the CPU kernel's order |
| Area (relative, not synthesised) | small: the lane is multiplier-free (bit-plane sums), like the Q4 lane | large: 64 fp32 multipliers + adders per lane group instead of integer bit-plane sums |
| Gate as written ("bit-exact vs `VZ_DT_MXFP4`") | **not reachable** | reachable only with the CPU kernel's summation order replicated |
| Gate it would need | "bit-exact vs an int8-activation MX reference (`tools/vz_mx_pack.py mx_int8_ref` + the RTL epilogue's float order); accuracy measured against `VZ_DT_MXFP4`" — **a change of the acceptance criterion, which only the owner can approve** | unchanged |
| Consistency with the rest of the engine | same activation handling as Q4 / Q8 (one quantised activation buffer feeds every format) | MX weights would use a different activation path than Q4 / Q8 |

## 3. Measured data for the decision
`tests/test_mx_pack_d2.py` → `results/a_items/d2_mx_analysis.json` (MEASURED-CPU; float64 reference and the C kernel).
Weights: six Qwen2.5-0.5B matrices (layers 0-1: `wq` 896×896, `w_gate` 4864×896, `w_down` 896×4864) — the VZM Q4
tensors dequantised and re-quantised to MXFP4 (no MXFP4 checkpoint is available on this machine). Activations: 16 real
token embeddings after RMS normalisation (K = 896 matrices) and 8 heavy-tailed Student-t(3) vectors (all matrices).

| Quantity (relative L2 error) | real embeddings | heavy-tailed |
|---|---|---|
| option (a) vs `VZ_DT_MXFP4` (mean / max) | 0.0045-0.0058 / 0.0067-0.0080 | 0.0093-0.0113 / 0.0107-0.0159 |
| the **current Q4 engine path's** own int8-activation effect on the same matrices (mean / max) | 0.0044-0.0058 / 0.0067-0.0079 | 0.0093-0.0113 / 0.0107-0.0160 |
| MXFP4 re-quantisation of the Q4 weights themselves (mean) | ≈ 0.11 | ≈ 0.11-0.12 |

Reading the numbers (facts, not a recommendation):
1. Option (a)'s distance from `VZ_DT_MXFP4` equals, to three digits, the activation-quantisation effect the engine
   already has on its Q4 path — the path that runs Qwen2.5-0.5B and OLMoE-1B-7B end to end with tokens identical to the
   CPU (`results/full_model/*.json`). Option (a) adds no error class the engine does not already have.
2. The weight format's own error (≈ 11 % here) is an order of magnitude larger than the activation effect (≈ 1 %).
   Caveat: these weights were Q4 first, so re-quantising them to MXFP4 compounds two quantisations; a native MXFP4
   checkpoint would show MXFP4's error alone. The ratio (weights dominate) is expected to hold but is not measured.
3. Neither option is bit-exact against `VZ_DT_MXFP4` unless (b) also copies the kernel's float summation order.

## 4. Work done that both options need (A7, non-conflicting)
- `tools/vz_mx_pack.py`: VZM MXFP4 tensor → the `vz_mx_lane` image (byte j = code[64g+j] | code[64g+32+j] << 4, two
  E8M0 per 64-group); round trip bit-exact against the numpy and the C dequantisation; byte layout and exact lane
  integers identical to those `rtl/vz_mx_lane.sv` is verified with (`tests/test_mx_pack_d2.py`).
- `mx_int8_ref`: the exact option-(a) result (integers from the lane, float64 epilogue) — the reference an option-(a)
  RTL epilogue would be checked against.
- Already present: `rtl/vz_mx_lane.sv` (HDL-SIM + FORMAL 64/64), `rtl/vz_fmt_dec.sv` (FP4 / FP8 / BF16 decode).

## 5. What happens after the decision
- (a) chosen: write the two-scale epilogue (`rtl/vz_epi_lane.sv` variant), a `fmt` flag in the QMVD descriptor, the MX
  image in `tools/vz_vzx2h2.py`; gate text updated by the owner; tests bit-exact vs `mx_int8_ref` (float order of the
  epilogue modelled), accuracy vs `VZ_DT_MXFP4` reported.
- (b) chosen: specify the fp32 lane and the reduction order of `matmul_mxfp4`; synthesise for area before building.
- Owner may also choose to change the CPU kernel's reference instead (e.g. an int8-activation CPU kernel) — that too is
  a change of the gate's reference and is listed only as a possibility.
