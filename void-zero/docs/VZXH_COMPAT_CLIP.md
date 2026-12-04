# VZX-H v2 extension: VPU op 20 = CLIP — compatibility plan and evidence

Date: 2026-12-04. Scope: the VZX-H v2 VPU command set (rtl/vz_vpu_simd.sv, engine2). VZX (compiler output) and VZM
(model files) are **not** changed. The v1 scalar VPU (rtl/vz_vpu.sv) is **not** changed.

## Why
OLMo-1B applies `clip_qkv` (q, k, v clamped to [-c, c]) in every layer. VZX already has `CLIP` (C runtime
`VOP_CLIP`: `y < -c ? -c : y > c ? c : y`), but the engine's VPU had no element-wise clamp, so OLMo-1B could not
run on engine2 (docs/VOID_ZERO_FULL_MODEL_ENGINE.md, "OLMo-1B — NOT RUN"). It cannot be composed exactly from the
existing commands (MAX / ... are reductions; there is no element-wise max / min).

## What changes
| item | before | after |
|---|---|---|
| SIMD VPU op 20 | error 1 (illegal op) | CLIP: `d[i] = FMIN(FMAX(a[i], -s), s)` with `s = mem[s]` |
| microcode (tools/vz_vpu.py → rtl/vz_vpu_ucode.svh) | 212 words, ops 0..15 | 216 words: the CLIP program (XOR sign, FMAX, FMIN, END) **appended**; ops 0..15 keep every entry address and every micro-instruction |
| `uentry` / `uprop` / `uinit` | 4-bit op argument | 5-bit op argument (same values for ops 0..15) |
| SIMD VPU illegal ops | 18..31 | 18, 19, 21..31 |
| v1 scalar VPU | ops 0..15; 16..31 error 1 | unchanged (op 20 still error 1: the v1 decoder checks `cmd_op[4]`) |
| engine2 sequencer | VPU / VPUD pass the 5-bit op | unchanged |

Op 20 (not 18) was chosen so that the existing negative test of `tests/test_rtl_simd.py` (op 18 → error 1) keeps
its meaning unchanged; 18 and 19 stay reserved.

## Compatibility argument
* Every VZX-H program valid before uses ops 0..17 only (anything else stopped the engine with error 1). For those
  ops the decoded properties, entry addresses, micro-instructions and cycle counts are identical, so such programs
  give the same memory, the same counters and the same errors — checked by re-running the existing suites
  (`test_rtl_simd`, `test_rtl_engine`, `test_rtl_a5`, `test_e2e_hw_path`, the full-model tests) on the new RTL.
* A program that uses op 20 on an engine built before this change stops with error 1 (detectable, never a silent
  wrong result). The translator only emits op 20 for VZX `CLIP`, i.e. only for models that could not run before.
* `rtl/vz_moe.sv` hard-codes the SIGMOID entry (34) and checks it at elaboration: unchanged (appending keeps it).

## Semantics difference (recorded, not hidden)
For every non-NaN input (normals, subnormals, ±0, ±inf) the result equals the C runtime bit for bit
(`tests/test_vzxh_clip.py`). For a NaN input the C runtime returns NaN; the engine returns +c (positive NaN) or
-c (negative NaN), because FMAX / FMIN use the total order of the bit patterns. A NaN in q / k / v already means a
broken forward pass; the engine's `nonfinite` flag reports NaNs produced by arithmetic elsewhere.

## Evidence
`tests/test_vzxh_clip.py` (results/a_items/vzxh_clip.json): semantics vs the C rule (6 bounds incl. 0, tiny,
huge, inf; 4,514 values); old ROM is a prefix of the new one; committed header == generator output; SIMD RTL
bit-exact + cycle-exact vs the model at L 4 / 8 / 16 with backpressure, in-place and unaligned operands; ops
18 / 19 / 21 / 31 still error 1 on the SIMD VPU; the v1 scalar VPU RTL rejects op 20 and 16 (error 1); engine2 runs a
VPUD CLIP and a v1-encoded VPU CLIP bit-exact vs tools/vz_a5.py. Formal: `rtl/formal/fv_vpu_simd*.ys` re-run on the
new RTL (results in REPORT_FORMAL_VERIFICATION.md). Labels: MODEL + HDL-SIM + FORMAL; no hardware.
