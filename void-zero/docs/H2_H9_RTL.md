# H2–H9: RTL units, engine, DMA, NoC, formal

**Status labels.**
* **HDL-SIM** = Icarus Verilog simulation.
* **FORMAL** = Yosys SAT k-induction.
* **SYNTH-EST** = Yosys `synth_xilinx -family xcup` cell counts (no place & route, no timing, no vendor tools).

No FPGA, no hardware, no clock frequency, no power. Nothing in this document runs on a board (blocker B1).

Reproduce:

```
python3 tools/vz_vpu.py gen                 # regenerate rtl/vz_vpu_ucode.svh from the Python microcode
python3 tests/test_rtl_engine.py            # H2-H8: 11 tests, writes results/h2_h9/rtl_test_results.json
rtl/formal/run_formal.sh [lanes|lanes-only] # H9: results/h9/formal_<name>.txt
rtl/synth_h2h9.sh [rest]                    # SYNTH-EST: results/h2_h9/hdl/synth_xcup_<top>.txt
```

Independent references:

* `tools/vz_vpu.py` is a bit-exact Python model of every block. It shares the fp32 rules of `rtl/vz_fp32.svh`:
  RNE, flush-to-zero, canonical NaN 0x7FC00000.
* The model is compared with float64 numpy and with the **C runtime** (a VZX program translated to VZX-H).
* The RTL is compared bit-exactly with the model.

## Units

| Phase | Unit | File(s) | Summary |
|---|---|---|---|
| H2 | Q8 lane | `rtl/vz_q8_lane.sv` | 64 × (u8 code × int8 act), bit-plane adder trees, 2-cycle latency, same contract as the Q4 lane |
| H2 | FP32 lane | `rtl/vz_fp32_lane.sv` | NE fp32 products → pairwise tree → sequential accumulate (router and small matrices) |
| H3 | VPU | `rtl/vz_vpu.sv`, `rtl/vz_vpu_ucode.svh` (generated, 212 micro-ops) | microcoded scalar fp32: ADD MUL SCALE ADDS EXP SIGMOID SILU SILU_MUL RSQRT RECIP AXPY SUM MAX DOT SUMSQ SUBS |
| H4 | Attention | `rtl/vz_attn.sv` | one head: n DOTs, softmax (SCALE/MAX/SUBS/EXP/SUM/RECIP/SCALE), P·V (SCALE + AXPY), i.e. 2n + 7 VPU commands |
| H5 | MoE | `rtl/vz_moe.sv` | ROUTE: softmax (mode 0) or sigmoid + bias (mode 1), top-k over E ≤ 1024, k ≤ 31, renorm, routed scale; COMB: Σ wⱼ·Yⱼ |
| H6 | Sequencer | `rtl/vz_engine.sv` | VZX-H 128-bit instructions: END, VPU, ATT, ROUTE, COMB, NORM (RMSNorm); error codes 1–12; cycle and VPU-busy counters |
| H7 | DMA | `rtl/vz_dma.sv` | AXI4 master, 32-bit, INCR bursts ≤ MAXB (16), no 4 KB crossing, SLVERR / DECERR / descriptor errors 1–6 |
| H8 | NoC | `rtl/vz_mesh_router.sv`, `rtl/vz_mesh.sv` | X × Y mesh, 5-port routers, XY routing, per-output round-robin, input FIFOs, local drop + count of bad destinations |
| H9 | Formal | `rtl/formal/*` | properties in `ifdef FORMAL` blocks inside the RTL, plus lane equivalence wrappers |

The VZX-H encoding is `[127:120] op | [119:112] sub | [111:96] len | a | b | d | s | x0 | x1` (16 bits each). The
fields per op are documented at the top of `rtl/vz_engine.sv` and in `tools/vz_vpu.py h_ins`.

The VPU algorithms are:

* **exp:** Cody–Waite reduction plus a degree-7 polynomial.
* **rsqrt:** magic 0x5F375A86 plus 3 Newton steps.
* **recip:** magic 0x7EF311C7 plus 3 Newton steps.
* **sigmoid:** clamp ±80, then exp and recip.

Cycle model per command (the RTL matches it exactly): `1 + 2·[S] + len·(3 + ucode_len + [not reduce]) + [reduce] + 1`.

## Verification results (HDL-SIM, `tests/test_rtl_engine.py`, 11/11 OK)

| Test | Result |
|---|---|
| Lint | Verilator `-Wall` clean for all 6 tops |
| Microcode | `rtl/vz_vpu_ucode.svh` equals a fresh `gen` |
| H2 Q8 lane | 300 groups, incl. extremes (\|dot\| = 2,088,960) and **100 real OLMoE Q8 groups** (`blk.3.wq`): exact integer dots |
| H2 FP32 lane | bit-exact vs model on **real OLMoE router rows** (`blk.3.router`), subnormal flush, ±1e30 cancellation; rel error vs f64 < 1e-5 |
| H3 VPU | all 16 ops plus error codes 1–8 (illegal op, len 0, A/B/D/S range, busy write, address): memory and cycles bit-exact |
| H3 accuracy (model vs f64) | exp ≤ 2 ulp (measured max 0.74), rsqrt < 2 ulp (1.29), recip < 2 ulp (1.23), sigmoid abs < 3e-7 (1.6e-7) |
| H4/H5/H6 program | 7-instruction VZX-H program (ATT n = 13, D = 32; NORM 64; ROUTE softmax 64/8; ROUTE sigmoid + bias 16/4 × 2.5; COMB; SILU_MUL): bit-exact; vs f64: attention 1e-5 abs, norm 1e-6 rel, routing ids equal to an independent `argsort` |
| H6 errors | illegal instruction (9), bad ATT/ROUTE/COMB parameters (10), VPU range (3): RTL halts with the model's code, memory identical |
| H6 real program | VZX programs (NORM + MAP chain; SROUTE with bias, ×2.5, renorm) run by the **C runtime** vs translated to VZX-H and run on the RTL: rel 1.1e-7, ids identical; unsupported ops (CLIP) are reported, not dropped |
| H5 Kimi-scale routing | E = 896, k = 16, sigmoid + bias, ×2.827 (random data in Kimi's geometry, **not Kimi weights**): bit-exact, ids = independent selection; **74,703 cycles** (VPU 45,954) |
| H7 DMA | 14 descriptors × 2 slave seeds (random AR/R/AW/W/B delays), 4 KB split, SLVERR / DECERR windows, errors 1/2/5/6: external and local memories bit-exact vs model, **0 protocol violations** (monitor: VALID held, payload stable, WLAST, burst length, 4 KB) |
| H8 mesh | 2×2, 3×3, 4×4 (two loads) with random injection and ejection back-pressure and mis-addressed packets: delivered exactly once, per-flow order kept, drops = expected, minimum latency = hops + 1 |

Recorded numbers: `results/h2_h9/rtl_test_results.json`. Test log: `results/h2_h9/test_rtl_engine.log`.

## H9 formal (Yosys `sat -tempinduct -prove-asserts -set-assumes`, results in `results/h9/`)

| Proof | Properties | Result |
|---|---|---|
| `mesh_router_x{0,1,2}_y{0,1,2}` (6 positions in a 3×3 mesh: corners, edges, centre) | FIFO occupancy ≤ depth; conservation in = out + dropped + occupancy; a flit leaves only on its XY port; never towards a missing neighbour; pop only when non-empty | **PROVEN** ×6 (final RTL, after the arbiter rewrite) |
| `dma_axi` | for **any** slave: AR/AW/W VALID held and payload stable until READY; burst length ≤ MAXB; no 4 KB crossing; aligned; WLAST exactly on the last beat; one burst at a time | **PROVEN** |
| `fv_q4_lane_el0..63`, `fv_q8_lane_el0..63` | lane output = reference dot for element `EL` (others 0): by linearity, per-element equivalence for all inputs means the lane equals the sum for all inputs | `results/h9/formal_fv_*_lane_el*.txt` |

A monolithic 64-element equivalence proof of the Q4 lane timed out after 26 minutes. That is why the per-element
(compositional) form is used, and it is recorded as such.

**Not formally verified:** VPU, attention, MoE, sequencer and the FP32 lane (simulation only).

## SYNTH-EST (Yosys, xcup; `results/h2_h9/hdl/`)

| Top | Cells | CARRY4 | FF | LUT6 | BRAM / DSP |
|---|---|---|---|---|---|
| `vz_q8_lane` | 27,549 | 1,378 | 728 FDCE | 1,621 | — |
| `vz_dma` (MAXB 16) | 1,439 | 61 | 269 FDCE | 34 | — |
| `vz_mesh_router` (FW 64, DA 2) | **5,301** (was 176,300 before the arbiter fix) | 103 | 77 FDCE + 1,280 FDRE | 708 | — |
| `vz_vpu` (AW 10) | 6,567 | 194 | 706 FDCE | 800 | 3 RAMB36E2, 2 DSP48E2 |
| `vz_engine` (AW 10, IAW 6) | 6,320 | 194 | 706 FDCE | 831 | 3 RAMB36E2, 2 DSP48E2 |
| `vz_fp32_lane` NE 1 / NE 2 | 1,790 / 3,456 | 75 / 150 | — | 185 / 413 | 2 / 4 DSP48E2 |
| `vz_fp32_lane` NE 4 (the tested configuration) | **FAILED: Yosys out of memory** at 12.8 GB (original), and with 6 GB and 9 GB caps (generate-tree version). A linear extrapolation from NE 1 / 2 gives ≈ 6.8 k cells: **EXTRAPOLATION, not a synthesis result** | | | | |

For comparison (phase 17): the Q4 lane is 14,109 cells and the ring NoC 30,553.

These are resource estimates only: no timing closure. The fp32 operators are single-cycle combinational and would
not close at high clocks.

## Changes made during H2–H9 (bugs found by the flow)

* **rsqrt accuracy:** 39 ulp with 2 Newton steps (seed error 3.4%). Fixed to 3 steps, now 1.29 ulp.
* **MoE limits:** E ≤ 64, k ≤ 8 raised to E ≤ 1024, k ≤ 31 (Kimi: 896 / 16), with a compatible encoding.
* **Mesh router area:** a `% 5` in the arbiter created 25 dividers. Replaced by add/subtract: 176,300 → 5,301 cells (8,161 for the intermediate version)
  (simulation PASS). The **first rewrite then FAILED formal induction**: it was exact only for rr ≤ 4, and induction
  starts from arbitrary (unreachable) states with rr = 5..7. The log is kept as
  `results/h9/formal_mesh_router_x0_y0_failed_before_fix.*`. The final form is exact for every 3-bit rr (checked
  exhaustively against `% 5`), and the 6 router proofs were re-run.
* **Router formal:** the first induction attempt failed (the counterexample was an unreachable FIFO slot holding a
  bad destination). Added the true invariant, now PROVEN.
* **DMA formal:** the first induction attempt failed (unreachable beat == blen in RD). Added the state invariants,
  now PROVEN.
* **FP32 lane:** Yosys OOM. Rewritten as an explicit generate tree with one shared accumulate adder; bit-exact tests
  unchanged.

## Limits (see `docs/ARCHITECTURE_REVIEW.md`)

* **Scalar VPU:** attention at about 11.5 cycles per n·D per head.
* **Top-k scan:** 2·E·k cycles.
* **Addressing:** 16-bit VZX-H addresses.
* **Sequencer scope:** it does not drive QMV tiles or the DMA.
* **Formats:** no MXFP4 / FP8 / BF16 in RTL.
* **DMA width:** 32-bit, one burst outstanding.
* **NoC:** no virtual channels.
* **ASIC readiness:** single-cycle fp, no SRAM macros / DFT / UPF.
