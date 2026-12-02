# VOID ZERO — Hardware Design (RTL prototype, Phase 17 + final audit)

**Status: RTL PROTOTYPE, verified in HDL SIMULATION; synthesised for resource ESTIMATES only.** No FPGA bitstream,
no place & route, no timing closure, no silicon. Nothing in this document is a measurement of a VOID processor.
Tools used (installed in this environment): Icarus Verilog 12 (simulation), Verilator 5.020 (lint), Yosys 0.33
(synthesis). Sources: `rtl/`, testbenches `rtl/tb/`, harness `tools/vz_hdl.py`, tests `tests/test_rtl.py`.

## 1. What the hardware computes
VOID's dominant instruction is `VQMV` (`y = x Wᵀ`, Q4G64 weights). Per 64-element group the engine computes
```
y[r] += dot(code[r,g,:], xq[g,:]) * s[r,g] * sx[g]  +  m[r,g] * xs[g]        (xs[g] = sx[g] * sum(xq[g,:]))
```
The RTL computes the **integer part `dot` exactly** (unsigned 4-bit codes × int8 activations, 64-element groups),
like the phase-16 AMX path. Phase 17: the float epilogue (`s·sx`, `m·xs`, sum over groups) was applied by the host.
**Final audit: the tile can now apply the epilogue itself (`EPI = 1`)** — IEEE binary32 units (`rtl/vz_fp32.svh`,
round-to-nearest-even, flush-to-zero) in a per-lane datapath (`rtl/vz_epi_lane.sv`) reduce the groups of a row to
**one fp32 value per row**, in a specified order:
```
acc = Σ_g f32(dot_g) · (s_g · sx_g)      off = Σ_g m_g · xs_g      (sequential, group 0 first)      y = acc + off
```
Integer dots and the EPI = 1 results are compared **bit-exactly** with independent numpy models
(`tools/vz_hdl.py expected_dots / epilogue_ref`); both are compared with the engine's AVX-512 kernel as a relative error
(~1e-7: the engine uses FMA and a different summation order).

## 2. Blocks
| File | Block | Function |
|---|---|---|
| `rtl/vz_qmv_lane.sv` | QMV lane | one Q4G64 group × int8 group per cycle; **multiplier-free bit-plane form** `dot = Σ_b 2^b Σ_k code_k[b]·act_k` (4 masked adder trees); 2-stage pipeline |
| `rtl/vz_fp32.svh` | fp32 arithmetic | `fp_mul`, `fp_add` (RNE, flush-to-zero), `f16_to_f32` (exact incl. f16 subnormals), `i2f` (exact for \|x\| < 2²⁴) |
| `rtl/vz_epi_lane.sv` | epilogue lane (final audit) | per lane: products registered (E1), sequential accumulation (E2), `y = acc + off` |
| `rtl/vz_tile.sv` | compute tile | 4 lanes, 4 weight banks (row-striped: row r → bank r mod 4, so all lanes read the same word address: **no bank conflicts by construction**), activation buffer, 4 result buffers, command decoder + control FSM, error unit, cycle counter |
| `rtl/vz_noc_ring.sv` | NoC | unidirectional ring, 556-bit flits, 1 hop/cycle, through-traffic priority, deflection when a node is not ready (no packet loss), per-source/destination ordering when the destination accepts |
| `rtl/vz_tile_node.sv` | network interface | decodes packets (WR_BANK, WR_ACT, CMD, RDBK), flow control, returns DONE (incl. error code and cycle count) and RESULT packets |
| `rtl/vz_cluster.sv` | multi-tile fabric | NT tiles + host/DMA port (node 0) on the ring |

### Tile command set and error handling
| Op | Meaning |
|---|---|
| 0 NOP · 1 QMV(wbase, rows, groups) · 2 CLRERR | anything else → error 1 |

Errors (sticky, command rejected, no state change): 1 illegal opcode · 2 rows/groups zero · 3 groups > activation
buffer · 4 weight window outside the bank · 5 results exceed the result buffer · 6 DMA write while busy (dropped) ·
7 DMA write address out of range (dropped). Result reads out of range return 0. The network interface additionally
drops and counts unknown packet types and writes with addresses ≥ 2¹⁶; every CMD gets exactly one DONE (also when
rejected), so a host never waits forever.

With `EPI = 1` the DMA port also writes per-(row, group) scale/min (f16 pair, `wr_meta = 1, wr_sel = 0`, same address
as the codes) and per-group `sx`/`xs` (`wr_meta = 1, wr_sel = 1`); error 5 then checks rows (not rows × groups) against
the result buffer. `EPI = 0` (default, used by `vz_tile_node` / `vz_cluster`) is unchanged.

Tile parameters used: LANES = 4, bank 2048 × 32 B per lane (256 KB weights / tile), activation buffer 64 groups
(K ≤ 4096), result buffer 1024 × int32 per lane. Peak: 4 lanes × 64 = **256 INT4×INT8 MAC per cycle per tile**,
128 B of weights per cycle per tile.

## 3. Verification — HDL SIMULATION (MEASURED in simulation, Icarus Verilog)
| Test | Data | Results compared | Bit-exact | Sim cycles | Notes |
|---|---|---|---|---|---|
| lane | extremes (all codes 15, act −127) | 1 | yes | — | −121920 |
| tile | random codes, 4 sizes/offsets (13×5 … 88×45, wbase 0…1000) | 65 … 3960 | yes | ideal + 3 | 10/10 error checks each |
| tile | **OLMoE `blk.3.wq`** rows 0–127, real layer-3 activation | 4096 | **yes** | 1027 (ideal 1024) | epilogue vs engine rel. L2 9.7e-8 |
| tile | **OLMoE `blk.3.wo`** rows 0–127 | 4096 | **yes** | 1027 | rel. L2 3.5e-7 |
| cluster 4 tiles + NoC | **OLMoE `blk.3.exp.12.w_down`** rows 0–95 (K = 1024), expert-12 activation | 1536 | **yes** | 5639 total / 2524 compute | rel. L2 2.5e-7 |
| cluster | **OLMoE `blk.3.exp.12.w_up`** rows 0–63 (K = 2048) | 2048 | **yes** | 7591 / 3420 | rel. L2 2.1e-7 |
| cluster | random 200 rows × 21 groups | 4200 | yes | 15432 / 6727 | + unknown packet, illegal CMD |
| tile | oversized command (1035 results > 1024) | — | rejected (err 5) | 0 | |
| **fp32 unit** (final audit) | random + ties, cancellation, signed zeros; f16 incl. subnormals; ints | 14 060 (exponents ±40) / 14 082 (full range incl. overflow/underflow) | **yes** (vs numpy + FTZ) | — | `results/final/hdl/fp32_unit_seed1.json` |
| **tile EPI = 1** (final audit) | random 53 rows × 25 groups, f16-subnormal scale, all-zero group | 53 rows | **yes** | 354 (ideal 350) | 10/10 error checks |
| **tile EPI = 1** | **OLMoE `blk.3.wq`** rows 0–127 | 128 rows (was 4096 group results) | **yes** | 1028 (ideal 1024) | vs engine rel. L2 **1.8e-7** (engine vs float64: 0.8e-7) |
| **tile EPI = 1** | **OLMoE `blk.3.wo`** rows 0–127 | 128 rows | **yes** | 1028 | vs engine rel. L2 **4.3e-7** (engine vs float64: 3.3e-7) |
Raw: `results/phase17/hdl/*.json`. Regression: `tests/test_rtl.py` (lint, lane, tile ×4, rejection, cluster ×2, real weights).

**Finding (HDL simulation):** in the cluster runs, "compute" (first CMD to last DONE) is 25× the ideal tile compute
time (exp.12.w_down: 96 ideal cycles per tile vs 2524) because all weights enter through **one** host port (one flit =
one 32-byte weight word per cycle) and per-group results leave the same way. This is the RTL-level confirmation of the
simulator's main conclusion (docs/PHASE11, PHASE16): VOID tiles must keep weights **resident** in their banks and must
**reduce over groups on the tile** (on-tile epilogue → one value per row instead of one per group: 16–32× less result
traffic). The on-tile epilogue now exists in the tile (`EPI = 1`, 32× fewer result words for K = 2048); carrying the
scale/min writes through the NoC (`vz_tile_node`) and resident weights are the next steps.

## 4. Synthesis — ESTIMATES (Yosys 0.33, `rtl/synth.sh`)
`synth_xilinx -family xcup` maps to UltraScale+-style primitives (LUT6, CARRY, FDRE/FDCE, RAMB36E2, DSP48E2). These are
pre-placement cell counts from an open-source flow, **not** vendor-tool utilisation, and there is **no timing / Fmax
figure** (no place & route available).

| Block | LUT (all sizes) | FF | RAMB36 | DSP | Source |
|---|---|---|---|---|---|
| QMV lane, first version (multipliers) | 1300 + DSP | 162 | 0 | 64 | (superseded) |
| QMV lane, multipliers forced to LUTs | ~10 000 | 162 | 0 | 0 | (superseded) |
| **QMV lane, bit-plane (final)** | **7 896** | 372 | 0 | 0 | `results/phase17/hdl/synth_xcup_vz_qmv_lane.txt` |
| **tile (4 lanes + banks + control)** | **31 879** | 2 194 | **120** | 1 | `synth_xcup_vz_tile.txt` |
| tile + network interface (`vz_tile_node`) | 32 021 | 2 284 | 120 | 1 | `synth_xcup_vz_tile_node.txt` |
| ring NoC, 5 nodes × 556-bit flits | 11 095 | 2 785 | 0 | 0 | `synth_xcup_vz_noc_ring.txt` |
| epilogue lane `vz_epi_lane` (final audit) | 3 146 | 128 | 0 | 6 | `results/final/hdl/synth_xcup_vz_epi_lane.txt` |
| **tile with on-tile epilogue (`EPI = 1`)** (final audit) | **44 519** | 2 985 | **124** (+ 84 RAM64M8) | **25** | `results/final/hdl/synth_xcup_vz_tile_epi.txt` |
| **cluster, 4 tiles (sum of the blocks above)** | **≈ 139 000** | **≈ 11 900** | **480** | **4** | estimate: Yosys needs > 15 GB for the flat cluster on this machine |

For scale only (no claim of fit or timing): 480 BRAM36 ≈ 17 Mbit of on-chip weight/result memory for 4 tiles, i.e.
1 MB of Q4 weights — a full OLMoE layer (~150 MB at Q4) needs ~150× more on-chip memory, which is why the design
direction is near-bank compute next to DRAM/HBM (docs/15) rather than SRAM-resident weights.

Final audit: the first `fp_add` (data-dependent loop bounds) made Yosys exceed 11–13 GB even for one lane; rewritten with
fixed-width barrel shifts and a priority encoder (same results on all 28 142 test vectors) it maps to ~1 350 cells.
The fp32 units are combinational (adder in the accumulation feedback path): **no timing claim**; a real implementation
pipelines them.

Observations: the first version mapped every 4×8-bit product to a DSP block (64 DSP per lane); the bit-plane lane uses
none. The result buffers were first inferred as 131 k flip-flops (a masked 2-D array write); one memory per lane fixed
it (120 BRAM36 = weight banks 4 × 64 KB + activations + results). LUT1 cells (~3 200 per lane) are Yosys buffers/
inverters that vendor tools would absorb; they are kept in the totals above.

## 5. HW/SW co-design and backend interface
* `tools/vz_hdl.py` is the **HDL-SIMULATION backend path**: it takes a real VZM tensor and the engine's real input,
  runs the RTL, applies the epilogue and returns `y`; every result it prints carries the label
  `HDL SIMULATION (Icarus Verilog), not hardware`.
* The runtime's backend registry (`vz_rt_backend_info`) keeps `FPGA` as **unavailable** (`vz_rt_set_backend` returns −2
  with a reason): an HDL simulation is never reported as hardware execution. Integrating the HDL path as a runtime
  backend (per-instruction offload of `VQMV` to the simulator) is possible through the existing offload hook but would
  be ~10⁵× slower than the CPU; it is not wired into the runtime.

## 6. What this is not / remaining work
| Item | Status |
|---|---|
| Physical processor / silicon | NOT STARTED — requires design team, PDK, tape-out |
| FPGA implementation | BLOCKED — no board, no vendor tools (Vivado/Quartus) in this environment, board specs UNVERIFIED (docs/PHASE12) |
| Timing closure / Fmax | NOT AVAILABLE (no place & route) |
| On-tile epilogue (scales, zero points, group reduction) | **IMPLEMENTED in the tile (`EPI = 1`), HDL simulation**; not yet carried through the NoC / cluster |
| Q8 / F32 lanes, vector unit (NORM, MAP, ROPE), attention unit, router | NOT IMPLEMENTED in RTL (ISA executes them on CPU) |
| External memory controller (HBM/DDR), real DMA engine | NOT IMPLEMENTED (host port stands in) |
| 2-D mesh NoC, multiple host ports | NOT IMPLEMENTED (ring prototype) |
| Formal verification, coverage closure | NOT DONE |
| Power / energy | NOT AVAILABLE (no power model, no hardware) |

## 6a. Milestone H1 work (master directive) — HDL SIMULATION and ESTIMATES only
| Step | Files | Result |
|---|---|---|
| H1.1 pipelined epilogue | `rtl/vz_fadd_pipe.sv` (3-stage adder: `fpa_s1/s2/s3` in `vz_fp32.svh`), `rtl/vz_epi_prod.sv` (one fp32 multiply per stage), `rtl/vz_epi_pipe.sv`; tile `EPI = 2` (row-interleaved issue: 3 row blocks per group, bubbles for a ragged last chunk); `stall` input (all EPI modes) | 3-stage adder bit-identical to `fp_add` (19 124 / 19 124 vectors); EPI = 2 bit-exact on OLMoE `blk.3.wq` / `wo` rows 0–127 (128 / 128, rel. L2 vs engine 1.8e-7 / 4.3e-7, same as EPI = 1); 1068 cycles (1056 issue slots + 12 latency) vs 1028 for EPI = 1; with 25 % random stall + a reset during a QMV: 128 / 128, errtests 12 / 12 |
| H1.1 logic depth | `results/h1/hdl/ltp_regcut_*.txt` | longest register-to-register path **32 cells** (pipelined) vs **124** (single-cycle EPI = 1 lane), flattened `synth_xilinx`, flip-flops cut: a depth ESTIMATE, not timing |
| H1.1 resources | `results/h1/hdl/synth_xcup_*.txt` | epilogue unit 3 329 LUT / 1 043 FF / 6 DSP (was 3 294 / 128 / 6); tile EPI = 2 **45 275 LUT / 6 807 FF / 124 RAMB36 / 26 DSP** (EPI = 1: 44 519 / 2 985 / 124 / 25) |
| H1.2 epilogue through the NoC | `vz_tile_node` packet types 7 (WR_WMETA) and 8 (WR_AMETA), `EPI` parameter on node and cluster | 4-tile cluster EPI = 2 on OLMoE `blk.3.exp.12.w_down` rows 0–95: **96 / 96 bit-exact**, 96 result packets instead of 1536, rel. L2 vs engine 3.0e-7; random 37×6, 61×12 (EPI = 2), 21×9 (EPI = 1) bit-exact; metadata packet with a bad address (or to an EPI = 0 tile) dropped and counted. Finding: one metadata flit per (row, group) doubles the load traffic through the host port (compute window 2414 vs 1228 cycles for 61×12) — packing 16 metadata words per flit is the next NoC step |
| H1.3 board wrapper | `rtl/vz_axi_tile.sv`, `rtl/tb/tb_axi_tile.sv` | AXI4-Lite registers (ID, CAPS, CTRL, STATUS, command, PERF, IRQ_EN, IRQ_STAT W1C, readback, HOLD), AXI4-Stream load (tready = 0 while busy) and result stream (tlast, backpressure), level interrupt; 23–24 / 23–24 protocol checks incl. SLVERR, wrapper/tile errors, reset during a QMV; bit-exact with 30–50 % load gaps and 40–70 % result backpressure; wrapper + tile 45 454 LUT / 7 002 FF / 128 RAMB36 (ESTIMATE) |
| H1.4 board requirements | `docs/H1_BOARD_REQUIREMENTS.md` | derived from measured / estimated numbers; no board chosen |
| H1.5 flow templates | `fpga/` | constraints + Vivado / Quartus templates, `sources.f`, static check; **never run** (B1) |

## 7. Reproduce
```
python3 tests/test_rtl.py                           # lint + simulation regression (9 tests)
python3 tools/vz_hdl.py fp --rows 50                # fp32 unit vs numpy
python3 tools/vz_hdl.py tile --epi --vzm /home/user/models/vzm/olmoe-1b-7b-q4.vzm --tensor blk.3.wo --rows 128
python3 tools/vz_hdl.py tile --vzm /home/user/models/vzm/olmoe-1b-7b-q4.vzm --tensor blk.3.wq --rows 128
python3 tools/vz_hdl.py cluster --vzm /home/user/models/vzm/olmoe-1b-7b-q4.vzm --tensor blk.3.exp.12.w_down --rows 96
rtl/synth.sh                                        # resource estimates -> results/phase17/hdl/synth_*.txt
```
