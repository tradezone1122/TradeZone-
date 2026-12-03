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

## 3. What is NOT formally proved (stated, not hidden)
- **Datapath arithmetic** (fp32 add / mul / div, exp, rsqrt, attention, quantiser, epilogue): checked by simulation
  (bit-exact against models and IEEE references), not by proof.
- The Q4 / Q8 lane proofs are **compositional**: each element's product is proved; the summation of the 64 terms is
  argued from structure and simulation, not machine-proved.
- Reduced parameters: the engine2 / VPU proofs use 2 lanes and tiny memories; the full-size designs are not proved.
- `vz_mesh_router_vc` (virtual channels), `vz_qmv_unit`, `vz_attn2`, `vz_moe`, `vz_tile`: **no formal proof** (simulation only).
- `vz_fmt_dec`: no proof, but an **exhaustive** simulation of every code (70,144 inputs) is a complete check of the
  input bits each format reads (BF16: code[15:0]; FP8: code[7:0]; MXFP4: code[3:0] × all 256 scales).
- No equivalence checking RTL ↔ netlist (no ASIC flow), no CDC formal (single clock domain).
