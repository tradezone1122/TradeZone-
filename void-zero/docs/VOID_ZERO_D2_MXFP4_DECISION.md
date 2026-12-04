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

## 6. Trade-off review, 2026-12-04 (Q-phase; facts only — no option chosen, the gate is unchanged)
Additional measured / derived facts for the owner's decision. Labels per line.

| Aspect | (a) int8-activation MX path | (b) fp32-activation MX datapath | source / label |
|---|---|---|---|
| Datapath per 64-element group per cycle | `vz_mx_lane`: 9,962 LUT, 478 FF, **0 DSP** (multiplier-free bit planes) | ≥ 64 fp32 multipliers: 64 × `vz_fmul_pipe` = 64 × (182 LUT, 181 FF, 2 DSP) = **11,648 LUT, 11,584 FF, 128 DSP**, *plus* 63 fp32 adders for the block / tree sums (not synthesised; an fp32 adder is typically larger than the multiplier's LUT part) | SYNTH-EST (Yosys `synth_xilinx -family xcup`, `results/a_items/synth_summary.json`); the (b) total is a lower bound composed from a measured unit, not a synthesised design |
| Lanes in the shipped engine build (L = 16) | 16 lanes → ~159 K LUT, 0 DSP for the MX lanes | ≥ 186 K LUT, ≥ 2,048 DSP for the multipliers alone | same composition, × 16; no P&R, no timing |
| Reduction order | free (integers are exact; one fp32 epilogue per group, order modelled bit-exactly like Q4) | must copy `matmul_mxfp4`'s AVX-512 order (16-lane block sums, 4 chains by block index mod 4, final tree) to be bit-exact — ties the hardware to one CPU kernel's implementation detail | `src/vz_qgemm.c` reading |
| Activation buffer | shared with Q4 / Q8 (int8, one quantisation per QMV, `reuse` across QMVs works) | separate fp32 activation buffer (4× the int8 buffer: 2^QACT_AW × 64 × 4 B = 32 KB at QACT_AW 7, per tile) | arithmetic from the RTL parameters |
| Accuracy vs `VZ_DT_MXFP4` | rel L2 0.45-1.1 % mean (same as the Q4 path's own activation effect, §3) | 0 if bit-exact; otherwise float-order level (~1e-7) | MEASURED-CPU (§3) |
| Weight bytes per element | MXFP4: 4 bits + one 8-bit E8M0 per 32 = **4.25 bits** (vs Q4G64 on the engine: 4 bits + f16 scale + f16 min per 64 = **4.5 bits**: MXFP4 streams 5.6 % fewer weight bytes) | same | format arithmetic; on the bandwidth-bound decode path the weight bytes set the QMV time (42.5 B / cycle measured on the Q4 path, HDL-SIM) |
| Gate wording | needs the owner to change "bit-exact vs `VZ_DT_MXFP4`" to "bit-exact vs `mx_int8_ref`; accuracy vs `VZ_DT_MXFP4` reported" | unchanged | — |
| Remaining RTL work | two-scale epilogue + descriptor `fmt` flag + image builder (small; lane already formally proven) | new fp32 lane, fp32 activation buffer and port, reduction tree in the CPU order, formal / HDL tests (large) | engineering estimate, not measured |
| Risk | accuracy is bounded by the same int8-activation effect already accepted for Q4 / Q8 end to end | area / DSP budget on an FPGA (B1) and frequency of a deep fp32 tree (unknown until P&R, B2) | — |

Other possible directions the owner may consider (listed, not recommended): (c) keep (a) in hardware and add an
int8-activation MXFP4 **CPU** kernel as the bit-exact reference (changes the reference, not the hardware);
(d) (b) with a tolerance-based gate instead of bit-exactness (removes the summation-order coupling, changes the gate).
Every option except (b)-bit-exact changes the A7 acceptance criterion and therefore needs the owner's decision. No
option is implemented in this phase.

## 7. Throughput, bandwidth and compatibility review (R phase, 2026-12-04; facts only — still no option chosen)
Read from `src/vz_qgemm.c` `matmul_mxfp4` (the gate's reference), the RTL parameters and the measured Q4 path.
Labels per line; nothing here is a hardware measurement.

**What "bit-exact vs `VZ_DT_MXFP4`" requires of option (b), precisely** (code reading):
- Per 32-element block, 16 lanes: `s = fma(w_odd, x_odd, w_even * x_even)` then `acc[b mod 4] = fma(s, scale, acc)`.
  Both are **fused** multiply-adds (one rounding). The repository's fp32 units are a separate multiplier
  (`rtl/vz_fmul_pipe.sv`) and a 3-stage adder (`rtl/vz_fadd_pipe.sv`); neither is a fused FMA. Option (b) needs a new
  fused fp32 FMA unit — two per lane per block (plus one multiplier) — that does not exist in the repository yet.
- The final reduction is `_mm512_reduce_add_ps(acc0 + acc1 + acc2 + acc3)`. The order of `_mm512_reduce_add_ps` is
  defined by the compiler's intrinsic header, not by the ISA, so the reference's last rounding steps depend on the
  compiler used to build the CPU runtime. A bit-exact (b) must copy that tree, and a compiler change could move it.
- The even / odd element split (16 even, then 16 odd per block) must also be reproduced.
- Subnormals: the engine's fp32 arithmetic flushes subnormal inputs to zero (`rtl/vz_fp32.svh`, FTZ), the CPU kernel
  does not (default MXCSR). E8M0 scale 0 decodes to 2^-127, a subnormal (`sct[0]` in the kernel), so a bit-exact (b)
  also needs subnormal-preserving FMAs — another unit that does not exist in the repository.

**Throughput (cycles per QMV), derived:**

| | (a) int8 activation | (b) fp32 activation |
|---|---|---|
| Weight elements the 256-bit weight port delivers per cycle | MXFP4 (4.25 bit / element) ≈ 60 | same ≈ 60 |
| Elements the datapath must consume per cycle to keep up | ≈ 60 → one `vz_mx_lane` (64 elements / cycle, integer, no loop-carried float dependency) | ≈ 60 → about 2 blocks / cycle; each of the 4 accumulator chains receives a block every 2 cycles, so a fused FMA latency above 2 cycles makes the chain the bottleneck **within one row**. Interleaving several rows in flight hides the latency (rows are independent), at the cost of rows × 4 × 16 fp32 accumulator registers |
| Steady-state limit | the weight port, as on the measured Q4 path (42.5 B / cycle, HDL-SIM) | the weight port if enough rows are interleaved; otherwise 128 / L_fma elements / cycle (L_fma = FMA latency in cycles), e.g. half the port rate at L_fma = 4 |
| Activation-side traffic per QMV | K bytes (int8) + one scale per 64, quantised once and reusable across QMVDs (`reuse` flag) | 4·K bytes (fp32) per QMV, re-read for every row block |

**Memory bandwidth (weights), arithmetic:** the decode path is weight-bandwidth bound in both options. MXFP4 moves
4.25 bits per weight (4-bit E2M1 + one 8-bit E8M0 per 32), Q4G64 moves 4.5 bits: −5.6 % weight bytes for either
option; the options do not differ here.

**Compatibility (formats and programs):**
- VZM: the `VZ_DT_MXFP4` tensor type already exists (CPU runtime); neither option changes VZM.
- VZX: unchanged by either option.
- VZX-H: both options need the QMVD descriptor to say "this matrix is MX" (e.g. a bit in the `flags` word, which today
  uses bit 0 = reuse). That is a VZX-H change and would follow the same procedure as the CLIP addition
  (`docs/VZXH_COMPAT_CLIP.md`: append-only, old programs keep their meaning, a test that the old encodings are still
  accepted / rejected exactly as before). It is not made in this phase.
- Engine image: (a) uses the existing `vz_mx_lane` byte layout (`tools/vz_mx_pack.py`, round trip bit-exact);
  (b) would need its own layout (even / odd planes per block as in the CPU kernel).

**Accuracy, restated:** (a) differs from `VZ_DT_MXFP4` by the int8-activation effect (0.45–1.1 % relative L2 mean,
MEASURED-CPU, §3) — the same effect the Q4 / Q8 path already has while producing tokens identical to the CPU on
Qwen2.5-0.5B, OLMoE-1B-7B and OLMo-1B (HDL-SIM). (b) bit-exact has zero difference by construction, at the cost listed
above. Neither has been measured on a native MXFP4 checkpoint (none is on this machine).

The decision remains the owner's (D2). Independent work continues without it.
