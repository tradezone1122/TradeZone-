# VOID ZERO — Formal Verification Report

Tool: Yosys built-in SAT solver, `sat -tempinduct` (base case from reset + k-induction). **PROVEN** below means: the
asserted properties hold in every reachable state, for every input sequence allowed by the stated assumptions, for the
stated parameters. Parameters are reduced where the full design is too large for the solver; this is stated per
proof and the claim is limited to it. Re-run: `rtl/formal/run_formal.sh` (H9) and `rtl/formal/run_formal_a.sh`
(A-items). Results: `results/h9/`, `results/a_items/formal/`.

## 1. Summary

| Proof | Design | Parameters | Result | Time |
|---|---|---|---|---|
| mesh_router ×6 positions | `rtl/vz_mesh_router.sv` (H8) | 4×4 mesh, corners / edges / centre | PROVEN | ~1 min each |
| dma_axi | `rtl/vz_dma.sv` (H7) | MAXB 16, LAW 6 | PROVEN | — |
| q4 lane ×64 elements | `rtl/vz_qmv_lane.sv` | compositional, one element each | 64/64 PROVEN | ~30 s each |
| q8 lane ×64 elements | `rtl/vz_q8_lane.sv` | compositional, one element each | 64/64 PROVEN | ~30 s each |
| **engine2_sequencer** (new) | `rtl/vz_engine2.sv` | L 2, AW 8, DMAX 16, IAW 2; sub-units abstracted | **PROVEN** | 6 s |
| **dma_mo_axi** (new) | `rtl/vz_dma_mo.sv` | OUTS 4, MAXB 16, LAW 6 | **PROVEN** (k = 6) | 15 s |
| **vpu_simd_control** (new) | `rtl/vz_vpu_simd.sv` | L 2, AW 6, DMAX 8 | **PROVEN** | 22 s |
| **vpu_simd_control_fp1** (new, A1) | `rtl/vz_vpu_simd.sv` + `vz_fmul_pipe.sv` | FP 1, L 2, AW 6, DMAX 8 | **PROVEN** | 22 s |
| mx_lane ×64 elements | `rtl/vz_mx_lane.sv` (A7) | compositional, one element each | 64/64 PROVEN | — |
| mesh_router_vc | `rtl/vz_mesh_router_vc.sv` (A6) | FW 10, DA 1, V 2; 3×3 positions | see §2.4 | ~1 h each |

**Re-run at the end of the Chief-Architect phase (2026-12-04)** after the engine changes of this phase (512-bit QMV
port, `QMW` / `QOUTS` / `MFS` / `VFP` parameters, second VPU read port, fused-sigmoid pipeline in `vz_moe`):
engine2_sequencer **PROVEN** (6-9 s) and vpu_simd_control **PROVEN** (`FP = 0`), and the same control properties with the pipelined
multiplier (`FP = 1`, `fv_vpu_simd_fp1.ys`) **PROVEN** (22 s); the FMUL values themselves are checked by simulation. The engine2 proof abstracts every sub-unit (QMV unit,
`vz_moe` with its new pipeline, DMA, VPU) as arbitrary behaviour, so it covers the sequencer only.

The H9 proofs (mesh, DMA) were re-run on the current RTL at the end of this session; see
`results/h9/formal_*.txt` and REPORT_FINAL_REGRESSION.md.

## 2. New proofs (A-items)

### 2.1 engine2 sequencer — for ANY behaviour of the units
The VPU, attention (H4, A2), MoE, QMV and DMA instances are **deleted** and every wire they drove becomes a free input
on every cycle (`setundef -anyseq -undriven`). So the properties hold whatever those units do, with one interface
contract (assumed here, **proved** for the VPU in 2.3): a VPU `done_err` carries a nonzero code.

Properties:
- legal FSM state; a VPU command is offered exactly while in ISS; descriptor reads exactly in DRD;
- at most one unit start pulse per cycle, and each start only from its own wait state;
- `done` only when the sequencer is back in idle;
- a host write never reaches the data memory while the engine is running (unless a unit owns the port);
- **no silent dropping:** a QMV or DMA error halts with code 13 / 14, the unit's own code copied, and the pc **not**
  advanced past the failing instruction;
- an error, once raised, stays until the next `start`;
- a host write while running is always reported (code 12, or an earlier nonzero code is kept);
- `done` with err 0 only after an END instruction.

Mutation check: 4 deliberately injected bugs (wrong legal-state bound, wrong done state, QMV error code cleared,
host-write detection removed) — **all 4 caught** (proof fails).

### 2.2 Multi-outstanding DMA (`vz_dma_mo`)
For any AXI slave that only returns R beats for accepted bursts (assumption; required by AXI):
- AR / AW / W payload stable while VALID and not READY;
- burst length ≤ 16, no 4 KB crossing, word-aligned addresses;
- **outstanding bursts ≤ OUTS**; zero outside the read state;
- **no new burst is raised after an error or when OUTS are in flight**;
- local-memory writes only while reading and **never after the first failing burst**;
- never AR and AW at the same time; the write-path invariants of `vz_dma`.

**Found by the proof:** the first version raised a new ARVALID in the same cycle that an error beat arrived (legal AXI,
but one wasted burst). Fixed in the RTL; the property is now proved. Mutation check: removing that fix, or allowing
OUTS + 1 bursts — **both caught**.

### 2.3 SIMD VPU control
- legal state; `done_err` ⇒ `done` and `err_code ≠ 0` (the contract used in 2.1); `done` only in idle;
- a successful `done` ends an accepted command (or is the same done held by a stall);
- an accepted command has a nonzero length.

**Found by the proof (real bug):** with `stall = 1` holding `done_err`, an `err_clr` cleared `err_code` and left
`done_err` up, so a consumer could see an error with code 0. Fixed: `err_clr` also clears `done` / `done_err`
(acknowledge). With `stall = 0`, as wired in `vz_engine2`, behaviour is unchanged (engine2 tests re-run: PASS).

### 2.4 VC mesh router (A6)
Properties (`ifdef FORMAL` in `rtl/vz_mesh_router_vc.sv`): no flit lost or duplicated (accepted = forwarded + dropped
+ buffered), no FIFO over/underflow, a flit leaves only through its XY output port and only when its VC has space, a
flit never changes VC, edge ports are never driven, malformed flits only at the local port. Runner:
`rtl/formal/run_formal_mesh_vc.sh` (positions of a 3×3 mesh; FW 10, DA 1, V 2; results
`results/a_items/formal/formal_mesh_router_vc_x<x>_y<y>.txt`). Position (1,1): PROVEN (3,432 s). The other eight
positions: all **PROVEN** — (0,0) 894 s, (0,1) 5,843 s, (0,2) 1,140 s, (1,0) 1,517 s, (1,2) 4,962 s,
(2,0) 538 s, (2,1) 1,675 s, (2,2) 2,803 s: **9 / 9 positions PROVEN** at these reduced parameters. At the full
parameters (FW 12, DA 2) the proof TIMED OUT and is not counted.
What this does **not** prove: deadlock freedom of a whole mesh. That rests on the standard argument (XY routing has no
cyclic channel dependency inside one class; the classes use separate VCs, so a blocked class cannot hold resources of
the other) plus the random mesh tests (`tests/test_rtl_mesh_vc.py`), not on a mesh-level proof.

## 3. What is NOT formally proved (stated, not hidden)
- **Datapath arithmetic** (fp32 add / mul / div, exp, rsqrt, attention, quantiser, epilogue): checked by simulation
  (bit-exact against models and IEEE references), not by proof.
- The Q4 / Q8 lane proofs are **compositional**: each element's product is proved; the summation of the 64 terms is
  argued from structure and simulation, not machine-proved.
- Reduced parameters: the engine2 / VPU proofs use 2 lanes and tiny memories; the full-size designs are not proved.
- `vz_qmv_unit` (incl. its AXI master and the new 512-bit path), `vz_attn2`, `vz_moe` (incl. the fused-sigmoid
  pipeline), `vz_tile`: **no formal proof** (simulation only, bit-exact against models). `vz_mesh_router_vc`: per-router
  properties only (§2.4).
- `vz_fmt_dec`: no proof, but an **exhaustive** simulation of every code (70,144 inputs) is a complete check of the
  input bits each format reads (BF16: code[15:0]; FP8: code[7:0]; MXFP4: code[3:0] × all 256 scales).
- No equivalence checking RTL ↔ netlist (no ASIC flow), no CDC formal (single clock domain).
