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
| **dma_w_axi** (Q2) | `rtl/vz_dma_w.sv` | DW 64, OUTS 4, MAXB 16, LAW 6 | **PROVEN** | 147 s |
| **dma_w_axi** (Q2) | `rtl/vz_dma_w.sv` | DW 256, OUTS 4, MAXB 16, LAW 6 | **PROVEN** | 446 s |
| **qmv_unit** (Q3) | `rtl/vz_qmv_unit.sv` | LANES 16, BANK_AW 6, OUTS 2, MW 1, WDW 256 | **PROVEN** | 16 s |
| **qmv_unit** (Q3) | `rtl/vz_qmv_unit.sv` | LANES 16, BANK_AW 6, OUTS 4, MW 1, WDW 256 | **PROVEN** | 21 s |
| **qmv_unit** (Q3) | `rtl/vz_qmv_unit.sv` | LANES 16, BANK_AW 6, OUTS 4, MW 8, WDW 512 | **PROVEN** | 35 s |
| qmv_unit (Q3) | `rtl/vz_qmv_unit.sv` | LANES 16, BANK_AW 6, OUTS 8, MW 8, WDW 512 | **TIMEOUT** (not counted) | 3,600 s |
| mesh deadlock, structural (Q6) | `tools/vz_mesh_cdg.py` (routing + protocol model) | 2×2 … 16×16 | acyclic (see §2.7) | < 1 s |
| **mesh_router_vc_wait** (Q6) | `rtl/vz_mesh_router_vc.sv` `FV_WAIT` | FW 10, DA 1, V 2, position (1,1) | **PROVEN** | 5,541 s |
| **moe_topk** (R8) | `rtl/vz_moe.sv` streaming top-k queue | PTOPK 1, FSIG 0, MAXE 64, 32-entry queue | **PROVEN** | 54 s |
| mesh delivery BMC (Q6) | `rtl/formal/fv_mesh_vc_deliver.*` | 2×2, 2×1 mesh | **BLOCKED** (2×2 out of memory; 2×1 only short bounded depths, see §2.7) | 21-85 s |
| mesh delivery BMC, z3 (R) | same, through yosys-smtbmc + z3 5.4.2 | 2×1 mesh, B 12, depth 24 | **TIMEOUT** at 1,800 s (step 8 of 24; not counted) | 1,800 s |
| **engine2_sequencer** re-run (R) | `rtl/vz_engine2.sv` after the start_pc / two-word host-port additions | as above | **PROVEN** | 7 s |
| **node_agent** (R) | `rtl/vz_engine2_node.sv` | WN 1, CQ 4 | **PROVEN** | 7-9 s |
| **node_agent** (R) | `rtl/vz_engine2_node.sv` | WN 2, CQ 4 | **PROVEN** | 6-9 s |
| **mesh_host_axil** (R) | `rtl/vz_mesh_host_axil.sv` | TXD 4, RXD 4 | **PROVEN** | 5-6 s |
| qmv_unit OUTS 8 re-run (R) | `rtl/vz_qmv_unit.sv` | LANES 16, BANK_AW 6, OUTS 8, MW 8, WDW 512 | **TIMEOUT** at 10,800 s (base cases k = 1, 2 proven; induction k = 2 unfinished) — not counted | 10,800 s |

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
What this does **not** prove: deadlock freedom of a whole mesh — see §2.7 for the structural CDG analysis and the
per-router bounded-wait property that it relies on.

### 2.5 General DMA `vz_dma_w` (Q2, 64 / 256-bit data path)
The AXI master properties of `vz_dma_mo` (§2.2) carried over to the wide engine: payload stable while VALID and not READY,
≤ 16 beats, no 4 KB crossing, beat-aligned addresses, ≤ OUTS bursts in flight, no new burst after an error, local writes
only before the first failing burst, never AR and AW together. **PROVEN** at DW 64 (147 s) and DW 256 (446 s)
(`rtl/formal/fv_dma_w_64.ys`, `fv_dma_w_256.ys`).

### 2.6 QMV unit `vz_qmv_unit` (Q3)
`rtl/formal/fv_qmv.ys`: the `vz_tile` instance is deleted (its outputs are free every cycle) and the data memory holds
arbitrary words; the AXI slave is modelled only by its obligations (R beats only for accepted bursts, in order, RLAST on
the last beat). Properties: AR payload held until accepted; weight reads only in the weight phases; ≤ 16 beats, beat
aligned, never across 4 KB; **≤ OUTS bursts in flight**; every phase ends with nothing requested and nothing in flight
(no abandoned burst); data-memory writes only while storing results and only inside y[0 .. M); **an AXI error response
is never dropped** (the unit ends with err 3 and never computes or stores with it); `done` only in idle. The proof found
a real issue in its first run (a descriptor stride that was not beat-aligned was not rejected); the unit now checks it
(commit 80ee86d). Results: OUTS 2 / MW 1 / WDW 256 **PROVEN** (16 s), OUTS 4 / MW 1 / WDW 256 **PROVEN** (21 s),
OUTS 4 / MW 8 / WDW 512 **PROVEN** (35 s, the 512-bit / 8-matrix configuration used by the engine); OUTS 8 / MW 8 / WDW
512 **TIMEOUT** at 3,600 s — not counted. Phase R re-run with a 3 h budget: base case k = 1 and k = 2 **proven** (a 2-cycle bounded proof), induction step k = 1 not inductive (length incremented, no counterexample), induction step k = 2 (371,972 variables, 1,061,615 clauses) unfinished at 10,800 s — **TIMEOUT, not counted** (`results/a_items/formal/formal_qmv_unit_outs8_mw8_w512_R_10800s.{txt,log}`). **Gap:** OUTS 8 is the configuration of the FPGA board build (`fpga/vivado/build_engine2.tcl.template`) and of the fast full-model engine runs (`tests/test_full_model_engine.py`), so for that build the QMV unit's control properties are covered only by the 2-cycle bounded proof plus simulation, not by a full proof. The tile arithmetic is covered by the lane proofs and simulation, not here.

### 2.7 Mesh-level deadlock freedom (Q6)
Three parts, each labelled by what it is:
1. **STRUCTURAL** — `tools/vz_mesh_cdg.py` builds the channel-dependency graph of the RTL's routing (XY, per VC,
   router FIFOs + ejection) **plus the protocol's message-dependency edges** (`rtl/vz_engine2_node.sv`: VC 1 requests may
   wait for VC 0 responses; VC 0 is always consumed). Acyclic for 2×2, 3×3, 4×4, 8×8, 16×16, 4×2, 2×8; the four negative
   controls (one VC for both classes, XY + YX in one VC, a wrap ring, both classes waiting on each other) are all cyclic,
   so the check can fail (`results/a_items/mesh_cdg.json`). An acyclic CDG is the classical sufficient condition
   (Dally & Seitz; message-dependency extension) given that every router forwards an eligible head in bounded time.
2. **FORMAL (per router)** — that bounded-time condition: `FV_WAIT` in `rtl/vz_mesh_router_vc.sv` counts, per input,
   the cycles its head flit is eligible (output VC has space) and not forwarded, and asserts it stays ≤ R − 1 (the
   round-robin pointer distance). `rtl/formal/fv_mesh_vc_wait.ys`, position (1,1) of a 3×3 mesh, FW 10, DA 1, V 2:
   **PROVEN** (5,541 s, together with all the A6 router properties). Other positions: not run (each ≈ 1-2 h);
   the centre position has the most ports (R = 5), the worst case for the bound.
3. **BMC of a whole mesh** — `rtl/formal/fv_mesh_vc_deliver.*` (a marked flit, any node / VC / time, arbitrary
   traffic everywhere else, all ejection ports ready, must be ejected at its destination on its VC within B cycles):
   2×2: minisat **out of memory** (4 GB, 14 steps). 2×1 (`results/a_items/formal/formal_mesh_vc_deliver_2x1.txt`):
   B 8 / depth 12 no counterexample; B 6, 8, 9 at depths 10-14 give **counterexamples that are legal queueing
   latencies** (7-10 cycles: the destination's ejection port is shared round-robin with that node's own
   self-addressed traffic) — in every trace the flit is delivered, once, at the right node, on its VC. A tight bound
   needs a depth of ≳ 20, beyond the solver's memory here; no SMT solver (z3 / boolector / yices / sby) is installed.
   **BLOCKED by tooling** for a whole-mesh delivery bound — not proven, not counted.
Simulation evidence (HDL-SIM, not proof): `tests/test_rtl_mesh_vc.py` and the cyclic COPY rings of
`tests/test_rtl_multi_engine.py`.

### 2.8 Streaming top-k queue in `vz_moe` (R8)
`rtl/formal/fv_moe_topk.ys` (`ifdef FORMAL` block of `rtl/vz_moe.sv`): for ANY key values on the memory read port and
ANY VPU behaviour, the 32-entry queue always holds (1) valid entries as a prefix, (2) keys sorted largest first,
(3) equal keys ordered by lower expert id (the scan's first-maximum rule, which the device model uses), and (4) a
ghost check: no key that has fallen off the end is larger than the last kept key, i.e. the queue holds a top-32 of
everything inserted since the route started. **PROVEN** (k-induction closes at step 1, 54 s) with helper invariants
(ids inserted in increasing order, E valid during a route). The first attempt without the E / phase invariants did
not close by induction step 7 and was stopped (not counted). Mutation check: making the insertion compare
non-strict (ties placed before earlier equal keys) makes the proof **fail** — caught. FSIG = 1 (fused sigmoid
stream) is not covered by this proof.

### 2.9 Multi-engine node agent `vz_engine2_node` (R2)
`rtl/formal/fv_node.ys` (`ifdef FORMAL` block of `rtl/vz_engine2_node.sv`), every input free (any mesh traffic, any
engine behaviour): VC 0 ejection is always ready (the deadlock-freedom contract), the agent injects only on VC 0, VC 1
is accepted only in IDLE with nothing pending, the state stays in range, the copy pipeline's occupancy (queue + two
read stages) never exceeds the CQ-entry queue, pipeline / queue contents exist only in the COPY state, and the two-word
engine write is used only with the two-word port (WN ≥ 2). **PROVEN** for WN 1 and WN 2 (6-9 s;
`results/a_items/formal/formal_node_agent*.{txt,log}`, re-run script `rtl/formal/run_formal_r.sh`). Mutation check: the
copy-queue admission `< CQ` changed to `<= CQ` makes the proof fail. Not covered: data values (checked word by word in
HDL-SIM, `tests/test_rtl_multi_engine_r2.py`).

### 2.10 AXI4-Lite → mesh host bridge `vz_mesh_host_axil` (R2)
`rtl/formal/fv_mesh_host_axil.ys`, TX / RX queues of 4 (the queue memories are bit-blasted; the logic is depth-generic),
every input free (any AXI-Lite master, any mesh): VC 0 never back-pressured; VC 1 ready only with RX room; queue
counters / pointers consistent; AXI-Lite B and R responses held stable until accepted and no request accepted while one
is pending; flit accounting RX_TOTAL + RX_DROPPED = flits offered since the last CLR (nothing lost silently); TX and RX
FIFO integrity (a freely chosen flit leaves unchanged and in order). **PROVEN** (k-induction length 1, 5-6 s,
`results/a_items/formal/formal_mesh_host_axil.{txt,log}`). Five mutations (VC 0 back-pressure, uncounted drop, RX
write at the head, B response dropped before acceptance, TX head skipping an entry) each make the proof fail.

### 2.11 Whole-mesh delivery bound with an SMT solver (R3)
z3 5.4.2 (open source, PyPI) was installed and driven through yosys-smtbmc on the 2×1 delivery model (B 12, depth 24,
3.5 GB, 1,800 s): **TIMEOUT** at step 8 of 24 (step 7 ≈ 4 min, step 8 ≈ 23 min) — slower than minisat on this model,
which reached depth 14 before running out of memory. `results/a_items/formal/formal_mesh_vc_deliver_z3.txt`. The
whole-mesh delivery bound remains **BLOCKED by tooling** (minisat: memory; z3: time); larger meshes were therefore not
attempted. The evidence stays: per-router bounded wait (PROVEN, centre position), acyclic CDG with negative controls
(STRUCTURAL, up to 16×16), and HDL-SIM stress.

### 2.12 QMV unit with MXFP4 (pre-hardware phase)
`rtl/formal/run_formal_mxf.sh` (template `fv_qmv.ys`, `-set MXF 0/1`). New assertions in `vz_qmv_unit` (`ifdef FORMAL`):
flags bit 1 (MXFP4) is never present in a state past the descriptor check of an MXF = 0 build, and the tile command is
never issued with it there. Results (k-induction, tile outputs free, any memory contents):

| MXF | OUTS / MW / WDW | Result |
|---|---|---|
| 0 | 4 / 1 / 256 | PROVEN 24 s (first attempt OOM-killed by a concurrent job: kept as `_OOMKILLED`, re-run alone) |
| 1 | 4 / 1 / 256 | PROVEN 23 s |
| 0 | 2 / 1 / 256 | PROVEN 13 s |
| 1 | 2 / 1 / 256 | PROVEN 13 s |
| 0 | 4 / 8 / 512 | PROVEN 26 s |
| 1 | 4 / 8 / 512 | PROVEN 20 s |

OUTS 8 (the board build) stays TIMEOUT (§2.6). The mx epilogue arithmetic (`vz_epi_lane` mx mode) is checked by
bit-exact simulation against the model (`tests/test_rtl_qmv_mx.py`, real Kimi experts), not formally.

## 3. What is NOT formally proved (stated, not hidden)
- **Datapath arithmetic** (fp32 add / mul / div, exp, rsqrt, attention, quantiser, epilogue): checked by simulation
  (bit-exact against models and IEEE references), not by proof.
- The Q4 / Q8 lane proofs are **compositional**: each element's product is proved; the summation of the 64 terms is
  argued from structure and simulation, not machine-proved.
- Reduced parameters: the engine2 / VPU proofs use 2 lanes and tiny memories; the full-size designs are not proved.
- `vz_attn2`, `vz_moe` (except the top-k queue with FSIG = 0, §2.8; the fused-sigmoid pipeline is not proved), `vz_tile`, `vz_multi_engine2` as a whole: **no formal
  proof** (the node agent's control and the host bridge are proved, §2.9 / §2.10) (simulation only, bit-exact against models). `vz_qmv_unit`: control / AXI / memory-port properties only
  (§2.6), with the tile abstracted. Mesh: per-router properties plus the structural CDG argument (§2.4, §2.7); no
  whole-mesh machine proof.
- `vz_fmt_dec`: no proof, but an **exhaustive** simulation of every code (70,144 inputs) is a complete check of the
  input bits each format reads (BF16: code[15:0]; FP8: code[7:0]; MXFP4: code[3:0] × all 256 scales).
- No equivalence checking RTL ↔ netlist (no ASIC flow), no CDC formal (single clock domain).
