# VOID ZERO — RTL Integration Report

Labels: **HDL-SIM** = cycle-accurate RTL simulation (Icarus or Verilator), cycles only, **no clock frequency, not
hardware**. **MODEL** = the Python reference of the RTL semantics (`tools/vz_a5.py seq2_exec`). Nothing here was run
on an FPGA or chip.

## 1. What is integrated: the VZX-H v2 engine (`rtl/vz_engine2.sv`)

One sequencer drives every unit through a shared data-memory port; the ISA and address widths are in
`docs/ISA_SPEC.md` §7.

| Unit | RTL | Driven by | In the OLMoE layer program |
|---|---|---|---|
| SIMD vector unit, 16 lanes (A1) | `vz_vpu_simd.sv` | VPU, NORM, VPUD | RMSNorm, RoPE, residual adds, SiLU·mul |
| Attention with descriptors, GQA, KV stride (A2) | `vz_attn2.sv` | ATTD | 16 heads per position |
| Attention per row (H4, compatibility) | `vz_attn.sv` | ATT | — |
| MoE routing / combine (H5) | `vz_moe.sv` | ROUTE, COMB | softmax top-8 of 64, combine |
| Quantised matrix-vector with weight streaming over AXI (A5) | `vz_qmv_unit.sv` + `vz_tile.sv` | QMVD | q, k, v, o + 8 experts × (gate, up, down) |
| AXI DMA (H7) | `vz_dma.sv` | DMAD | router weights → local memory |

**Error handling (no silent dropping):** every failure halts the program with a code (9–15, plus the unit's own QMV /
DMA code) — tested in `tests/test_rtl_a5.py` (illegal op, bad parameter, pc range, host write while running,
QMV errors, DMA errors and a 64 K-page crossing, descriptor beyond memory) and **proved** for any unit behaviour in
`docs/REPORT_FORMAL_VERIFICATION.md` §2.1.

## 2. Full OLMoE layer on the engine vs the C runtime (A5 gate)

`tools/vz_a5_olmoe.py` → `results/a5/olmoe_layer.json`. OLMoE-1B-7B Q4-AW, **layer 3**, three decode positions on real
tokens (KV cache grows 1 → 3). The layer input is the C runtime's hidden state h3; the output is compared with the
C runtime's h4 and with an independent float64 evaluation of the same quantised weights. Simulator: Verilator 5.020.
External weight image: 225.5 MiB (attention + all 64 experts + router).

| Position | KV | Bit-exact vs MODEL | VPU cycles = MODEL | Experts = float64 | rel dev vs C | rel dev vs f64 | rel C vs f64 | Cycles |
|---|---|---|---|---|---|---|---|---|
| 0 | 1 | **yes** | yes | yes (39, 61, 15, 63, 43, 51, 29, 22) | 1.43e-7 | 1.65e-7 | 2.24e-8 | 2,607,336 |
| 1 | 2 | **yes** | yes | yes | 1.59e-7 | 1.27e-7 | 9.06e-8 | 2,460,092 |
| 2 | 3 | **yes** | yes | yes | 1.23e-7 | 7.75e-8 | 6.75e-8 | 2,460,364 |

(rel = max |a − b| / max |b| over the 2,048 outputs.)

**Numeric differences, explained.** The engine equals its model bit for bit, so every difference to the C runtime
is a difference in fp32 operation order between the RTL's datapaths (lane epilogue order, RMSNorm reduction tree,
softmax / exp microcode) and the C kernels (AVX-512 reductions). Both are ~1e-7 from float64, the size expected for
fp32 with different summation orders. Routing decisions (top-8 experts) are identical to float64 at all positions;
expert weights agree to ≤ 4e-7 absolute.

**Cycle breakdown (position 1, typical):**

| Part | Cycles | Share |
|---|---|---|
| QMV (weight streaming + tile compute), 28 QMVD | 2,403,248 | 97.7% |
| VPU (all vector work) | 54,927 | 2.2% |
| Attention (16 heads, KV 2) | 2,928 | 0.1% |
| DMA (router weights, position 0 only) | 147,456 at pos 0, 0 after | — |
| **Total** | **2,460,092** | |

Weights streamed per position: 37,748,736 bytes = 1,179,648 beats of 32 B, i.e. **0.49 beats per QMV cycle** — the
256-bit read port is half used. The layer is weight-streaming-bound, as the architecture review predicted. Why the port
is only half used (the separate code / meta phases, the quantiser and tile-compute phases between streams, the
pipeline drain per pass, or the testbench memory model) has **NOT been analysed** yet; `max_outstanding` = 4 shows
the request queue does fill. Converting cycles to time needs a clock frequency, which requires place-and-route:
**NOT MEASURED**.

**Bug found by this run (fixed):** the first run timed out at position 0 (200 M-cycle watchdog; kept in
`results/a5/olmoe_layer.log`). `vz_qmv_unit` narrowed the remaining-beat count to 9 bits before comparing it with 16;
at 512, 1,024, … beats left it produced ARLEN = 255, a burst across 4 KB and a hang. Earlier tests never had ≥ 512 beats
in one phase. Fixed; regression test `TestQmvUnit.test_long_burst_stream` hangs on the old RTL and passes on the new.

## 3. Unit-level verification (all HDL-SIM, bit-exact unless stated)

| Unit | Test | Result |
|---|---|---|
| Engine2 full 13-instruction program + error paths | `tests/test_rtl_a5.py TestEngine2` (Verilator) | PASS, bit-exact, VPU cycles equal model |
| QMV unit: passes, expert index, reuse, AXI gaps, errors, long streams | `TestQmvUnit` (Icarus) | PASS |
| SIMD VPU, MAC attention (A1 / A2) | `tests/test_rtl_simd.py` | see REPORT_FINAL_REGRESSION.md |
| H2–H9 units | `tests/test_rtl.py`, `tests/test_rtl_engine.py` | see REPORT_FINAL_REGRESSION.md |
| Multi-outstanding DMA | `tests/test_rtl_dma_mo.py` | H7 suite identical memory effect; 1,024 words at 100-cycle latency: 7,553 → 1,937 cycles (3.9×) |
| MXFP4 / FP8 E4M3 / FP8 E5M2 / BF16 decoder | `tests/test_rtl_fmt.py` | exhaustive, 70,144 codes, 0 mismatches |
| Pipelined fp32 multiplier | `tests/test_rtl_fmul.py` | bit-identical to `fp_mul`, with random stalls; = IEEE where no flush-to-zero applies |
| NoC router with 2 virtual channels | `tests/test_rtl_noc_vc.py` | no loss / duplication / reordering; with class 0 blocked, class 1 still delivered (2,255 vs 0 flits) |

## 4. Not integrated yet — state of the previous session (kept for history; superseded by §5)
The A-item units were verified **standalone**; the engine then still used the earlier units:
- `vz_engine2` instantiates `vz_dma` (one burst outstanding), not `vz_dma_mo` (port-compatible; NOT DONE).
- QMV supports Q4G64 only; `vz_fmt_dec` (MXFP4 / FP8 / BF16) is not wired into a datapath (NOT DONE).
- `vz_fmul_pipe` is not used by `vz_vpu_simd` (the VPU still uses single-cycle fp functions) (NOT DONE).
- `vz_mesh_router_vc` is not used by `vz_mesh` (NOT DONE).
- Only one OLMoE layer (layer 3) and three positions were run on the engine; a whole model was not.
- Simulator note: Verilator 5.020 mis-simulated fp function calls nested inside clocked loops; the RTL was rewritten to
  move those calls into combinational logic. **That first rewrite (commit 175af8c) used `always_comb` loops that write
  arrays element by element, which made Icarus loop forever in delta cycles: every Icarus test of `vz_vpu_simd` /
  `vz_attn2` (`tests/test_rtl_simd.py`) hung from that commit on.** This was only found by the final regression
  (an earlier statement here that both simulators agreed was wrong — it had not been re-checked in Icarus). Fixed with
  generate blocks and continuous assigns; now `test_rtl_simd` (Icarus, 8/8) and the engine2 tests (Verilator, 16/16)
  pass on the same RTL, and the VPU formal proof was re-run (PROVEN).

## 5. Update 2026-12-04 (Chief-Architect phase)
Of the §4 list: `vz_dma_mo` **is** in engine2 (previous session); `vz_fmul_pipe` **is** used by `vz_vpu_simd` when
`FP = 1` (engine2 `VFP = 1`); whole models (not one layer) run on the engine. Still not integrated: `vz_fmt_dec` /
`vz_mx_lane` in the QMV datapath (decision D2), `vz_mesh_router_vc` / `vz_mesh_vc` with engines (single engine).

New engine2 build parameters (defaults = previous behaviour; each re-verified bit-exact against the device model):

| Parameter | Unit | Effect | Verification (HDL-SIM) |
|---|---|---|---|
| `QWDW` 256 / 512 | `vz_qmv_unit` | weight-port width; 64-byte beats, 4 KB rule and DECERR in beats; alignment error on 64-byte bases | `TestQmvWideMeta` 4 builds, misaligned-base error (13, 2); Qwen token |
| `QMW` 1 / 8 | `vz_tile`, `vz_qmv_unit` | meta entries per tile write (8 sub-banks) | idem |
| `QOUTS` | `vz_qmv_unit` | outstanding QMV bursts | Qwen token at latency 100 |
| same-cycle refill (`BYP`, automatic when `QMW > 1` or `QWDW > 256`) | `vz_qmv_unit` | beat buffer accepts a new beat in the cycle it drains | idem |
| `MFS` 0 / 1 | `vz_moe`, `vz_vpu_simd` (`rd2_data`) | sigmoid + bias of routing fused into a pipeline in `vz_moe` (shared microcode ALU `rtl/vz_ualu.svh`) | `tests/test_rtl_topk.py TestFusedSigmoidTopK` (ties, NaN, ±inf, cross-check with the unfused path) |
| `VFP` 0 / 1 | `vz_vpu_simd` | FMUL on 3-stage `vz_fmul_pipe` | `tests/test_rtl_simd.py` (L16, L8 with stalls) |

Full-model results: `docs/VOID_ZERO_FULL_MODEL_ENGINE.md`. Formal status of engine2 after these changes: the
sequencer proof was re-run (PROVEN, `results/a_items/formal/formal_engine2_sequencer.*`); the QMV unit and `vz_moe`
have no proof of their own (they are abstracted / tested).
