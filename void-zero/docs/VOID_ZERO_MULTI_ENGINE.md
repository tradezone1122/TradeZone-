# VOID ZERO — multi-engine architecture and execution (Q6)

Status labels: **HDL-SIM** (Verilator, testbench AXI memory models, cycles only — no frequency, no bandwidth, not
hardware), **STRUCTURAL** (graph analysis of the routing / protocol model), **FORMAL** (Yosys SAT k-induction).
Nothing in this document is a hardware measurement.

## 1. What exists

| Piece | File | Role |
|---|---|---|
| VC mesh | `rtl/vz_mesh_vc.sv`, `rtl/vz_mesh_router_vc.sv` (A6, existing) | X x Y mesh, 2 virtual channels, XY dimension-order routing, credit-free valid/ready FIFOs |
| Node agent | `rtl/vz_engine2_node.sv` (new) | turns request flits into engine2 host-port operations, emits responses / peer data |
| Multi-engine top | `rtl/vz_multi_engine2.sv` (new) | host port at node 0, one engine2 + node agent at every other node; each engine has its own AXI weight / data masters |
| Testbench | `rtl/tb/tb_multi_engine2.sv` (new) | host script driver (send / wait / poll), per-engine AXI memory models |
| Host helpers | `tools/vz_multi.py` (new) | flit encoding, `Host` program builder, Verilator build / run |
| Deadlock analysis | `tools/vz_mesh_cdg.py` | channel-dependency graph incl. message-dependency edges, with negative controls |
| Tests | `tests/test_rtl_multi_engine.py` | tensor-parallel QMV + gather + SiLU (bit-exact), deadlock stress, refusals |
| TP scheduler | `tools/vz_tp.py` (new) | runs an unmodified single-engine VZX-H program tensor-parallel over the engines |
| Integration test | `tests/test_multi_engine_e2e.py` (new) | OLMoE-1B-7B layer from VOID LANG on 3 engines, bit-exact (§4.1) |

engine2 itself is unchanged: the node agent drives the same host port (`imem_we`, `h_we`, `h_ra`/`h_rd`, `start`,
`busy`, `done`, status) that `rtl/vz_engine2_axi.sv` drives from AXI-Lite. VZX / VZX-H / VZM are unchanged.

## 2. Flit format and commands (FW = 128)

```
[127:124] dest x  [123:120] dest y  [119] VC  [118:115] cmd  [114:111] src x  [110:107] src y
[106:96] tag      [95:64] addr      [63:32] d0  [31:0] d1
```

| VC | cmd | name | effect |
|---|---|---|---|
| 1 | 1 | WR | data memory[addr] = d1 (refused while the engine runs: counted, consumed) |
| 1 | 2 | IWL | instruction staging [63:0] = {d0, d1} |
| 1 | 3 | IWH | instruction memory[addr] = {d0, d1, staging} (refused while running) |
| 1 | 4 | START | start the engine; DONE goes back to the requester (refused while running) |
| 1 | 5 | RD | -> RDATA (d1 = memory[addr], d0[0] = refused) |
| 1 | 6 | STAT | -> STATR (d0 = status incl. refused count, d1 = WRD words received, addr = cycles) |
| 1 | 7 | COPY | stream memory[addr .. addr+n) as WRD flits to node (d1[31:28], d1[27:24]) at d0; n = d1[23:0]; then COPYDONE |
| 0 | 8 | WRD | peer data write memory[addr] = d1 |
| 0 | 9 | RDATA | read response |
| 0 | 10 | STATR | status response |
| 0 | 11 | DONE | d0 = {nonfinite, dma_err, qmv_err, err_code}, d1 = engine cycles |
| 0 | 12 | COPYDONE | d0[0] = refused |

COPY is the engine-to-engine path: data moves memory -> mesh -> memory without passing through the host.

## 3. Deadlock freedom

Two independent arguments, both required:

1. **Routing level (within one VC).** XY dimension-order routing on a mesh (no wrap links) has an acyclic channel
   dependency graph (Dally & Seitz). The router never changes a flit's VC.
2. **Protocol level (between VCs).** A node agent may hold VC 1 ejection (stop accepting requests) only while it is
   producing VC 0 flits (RDATA / STATR / WRD / COPYDONE / DONE). VC 0 is accepted unconditionally by every node and by
   the host (`ej_ready[0] = 1`). So the only message dependency is VC 1 -> VC 0, and VC 0 depends on nothing.

`tools/vz_mesh_cdg.py` builds the combined graph (router input FIFOs, ejection channels, routing edges plus
`eject(n, VC1) -> inject(n, VC0)` protocol edges) and searches for cycles (`results/a_items/mesh_cdg.json`,
STRUCTURAL):

| Mesh | channels | dependencies | acyclic |
|---|---|---|---|
| 2x2 | 32 | 52 | yes |
| 3x3 | 84 | 179 | yes |
| 4x4 | 160 | 376 | yes |
| 8x8 | 704 | 1864 | yes |
| 16x16 | 2944 | 8200 | yes |
| 4x2 | 72 | 144 | yes |
| 2x8 | 152 | 328 | yes |

Negative controls, which must and do produce cycles, show that the checker can fail:
- requests and responses in one VC;
- XY and YX routing mixed in one VC;
- a unidirectional wrap ring;
- both classes waiting on each other.

An acyclic CDG only gives deadlock freedom if every router eventually forwards an eligible head flit (no starvation
inside a router). That per-router liveness is the bounded-wait property added to `rtl/vz_mesh_router_vc.sv` under
`FV_WAIT` (`rtl/formal/fv_mesh_vc_wait.ys`): an eligible head waits at most R-1 cycles. Its proof status is in
`docs/REPORT_FORMAL_VERIFICATION.md`. A whole-mesh delivery bound by BMC (`rtl/formal/fv_mesh_vc_deliver.*`) ran out of
memory on 2×2 with the available SAT solver (minisat via Yosys; no SMT solver is installed). On 2×1 only short depths
fit, and their counterexamples are legal 7-10-cycle queueing latencies (the flit is always delivered, once, at the
right node, on its VC). It is recorded as BLOCKED by tooling, not as proven.

## 4. HDL-SIM results

`tests/test_rtl_multi_engine.py` (2 x 2 mesh = host + 3 engines, L 16, AW 16, DMAX 256, QWDW 256, DDW 32). Results are in
`results/a_items/multi_engine.json`.

- **Tensor-parallel QMV + gather + SiLU.** Q4 matrix [96, 256], 32 rows per engine.
  - Each engine streams only its slice from its own weight port and runs `QMVD`.
  - The partial vectors are gathered on engine 0 by COPY (e1 -> e0, e2 -> e0).
  - Engine 0 then runs SiLU over all 96 values.
  - The host reads back the gathered y and the SiLU output. Both are **bit-identical** to the single-engine device
    model (`tools/vz_a5.py seq2_exec`, un-split QMVD + SiLU).
- **Deadlock stress.** Six COPY streams of 600 words each.
  - First a cyclic ring 0 -> 1 -> 2 -> 0, with all three engines injecting and ejecting at the same time; then the
    reverse ring.
  - Host STAT / RD requests are queued behind the copies.
  - Result: all six COPYDONE, nothing dropped, and every destination word checked.
- **Refusals.** While engine 0 runs, the agent consumes and refuses WR, IWH, START, RD and COPY (5 refused). RD and
  COPYDONE carry the refused flag, memory is unchanged, and one DONE is returned.

### 4.1 A real model layer, compiled from VOID LANG, tensor-parallel on 3 engines
`tools/vz_tp.py` + `tests/test_multi_engine_e2e.py` (`results/a_items/multi_engine_e2e.json`), HDL-SIM:

```
lang/olmoe.void (attention_block + moe, unmodified) -> voidc -> VZX -> tools/vz_vzx2h2.py -> VZX-H v2 (single-engine
program, unchanged) -> tools/vz_tp.py -> host script -> rtl/vz_multi_engine2.sv (2 x 2 mesh, 3 x engine2)
```

The scheduler splits every QMVD by output rows over the 3 engines; each engine streams only its slice from its own
weight port. It broadcasts x (and, for expert QMVDs, the routed expert index) from engine 0 to the others over the
mesh, gathers the y slices back to engine 0, and restores engine 0's descriptor afterwards. Attention, routing,
norms and element-wise ops run on engine 0. VZX-H has no control flow, so cutting the program at QMVDs is exact.

The test uses OLMoE-1B-7B layer 3 with real Q4-AW weights and real top-8 expert routing over 3 decode positions
(tokens 535, 426, 6911):

| Check | Result |
|---|---|
| Layer output at every position == single-engine device model | **bit-exact** (3/3) |
| Engine 0's **entire** data memory (262,144 words: KV cache, routing, all intermediates) after 3 positions == single-engine model | **bit-exact** |
| vs C runtime full-model hidden state after layer 3 | rel 1.2e-7 - 1.6e-7 (< 1e-5) |
| DONE status / COPYDONE refusals / dropped flits / timeouts | all 0 |
| QMVD split / program segments on engine 0 | 84 / 42 (28 and 14 per position) |
| x words broadcast / y words gathered over the mesh | 294,912 / 81,216 |
| Cycles per decode position, 3 engines (positions 1, 2) | 1,312,371 / 1,312,643 |
| Same positions, single engine (`results/e2e_hw/e2e_hw_path.json`) | 2,451,983 / 2,452,255 |
| Speed-up | **1.87×** (HDL-SIM, testbench AXI latency 0, each engine with its own weight port) |

**Why 1.87× and not 3×.** QMV is 2.39 M of the 2.45 M single-engine cycles, so the ideal is close to 3×. Two costs
remain:
- Broadcast and gather move one 32-bit word per 128-bit flit: each QMVD sends K words to 2 engines and receives 2/3
  of M back.
- Every QMVD and every segment is a separate host-driven program (load, START, DONE round trip).

Both are protocol costs, not engine costs. Next steps: multi-word data flits, a multicast broadcast, and programs
kept resident in each engine.

The cycle counts are in the JSON. They are HDL-SIM cycles of this configuration and testbench memory latency, and are
not a throughput claim.

## 5. Limits (honest)

- **Engine count is cycle-limited.** One engine per mesh node; X, Y ≤ 15 by the 4-bit coordinates.
- **Host bridge.** The host is a mesh port. A board-level bridge (AXI-Lite or PCIe to the node-0 port) is not written. On
  one FPGA the per-engine `vz_engine2_axi.sv` wrapper remains the integration path.
- **Data movement.** COPY moves 32 bits per flit (one word per 128-bit flit), which is simple but not
  bandwidth-efficient. A burst / multi-word flit format would be the next step.
- **Multi-engine runtime.** Tensor-parallel QMV scheduling of any single-engine VZX-H program exists
  (`tools/vz_tp.py`, §4.1). Expert-parallel placement (whole experts per engine, as in the S2 ARCH-SIM) and pipeline
  parallelism are not written. The CPU multi-device runtime (`docs/S6_MULTI_DEVICE_RUNTIME.md`) is not connected to
  this RTL. The host is a testbench script, not a driver.
- **Not on hardware.** Not synthesized for a board, and no timing has been measured.
