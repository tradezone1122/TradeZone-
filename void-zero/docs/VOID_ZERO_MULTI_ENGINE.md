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

## 5. Limits (honest) — Q6 text, with the R-phase status in brackets

- **Engine count is cycle-limited.** One engine per mesh node; X, Y ≤ 15 by the 4-bit coordinates. COPYM's node mask
  covers node indices 0-7 only (R2).
- **Host bridge.** [R2: written — `rtl/vz_mesh_host_axil.sv`, AXI4-Lite → node-0 port, §6.4.] A PCIe endpoint is vendor
  IP and is not in the repository; it only has to present AXI4-Lite to the bridge.
- **Data movement.** [R2: two words per data flit when DDW ≥ 64; COPY pipelined to ~1 flit / cycle, §6.1.] Multicast
  is done by the node agent (one read, one flit per destination from one injection port), **not** by replication in
  the routers, so it saves memory reads and request flits but not link bandwidth at the source.
- **Multi-engine runtime.** Tensor-parallel scheduling of any single-engine VZX-H program (`tools/vz_tp.py`), now with
  multicast / two-word / resident / descriptor-diff options (§6.3), expert-parallel placement of the routed experts'
  whole FFNs (§6.3a; static slot → engine assignment, NOT weight-partitioned EP), and a WHOLE model (Qwen2.5-0.5B) on
  3 engines (§6.5). Pipeline parallelism is not written. The CPU multi-device runtime is not connected to this RTL.
  The host is a testbench driver loop (the reference procedure for a driver: `docs/VOID_ZERO_FPGA_DEPLOYMENT.md` §2.2).
- **Not on hardware.** Not synthesized for a board, and no timing has been measured.

## 6. R phase (2026-12-04): data movement, multicast, resident programs, host bridge, whole model

All results HDL-SIM (Verilator, testbench AXI memory models with latency 0, cycles only). Not hardware speed-ups.

### 6.1 Protocol additions (VZX / VZX-H / VZM unchanged; old commands unchanged)

| VC | cmd | name | effect |
|---|---|---|---|
| 1 | 4 | START | (extended) addr[15:0] = first instruction (resident programs; 0 = the Q6 behaviour) |
| 1 | 13 | COPYM | multicast COPY: d1[31:24] = node mask (node index y·X + x < 8), n = d1[23:0]; memory is read ONCE, one data flit per destination; one COPYDONE |
| 1 | 14 | WR2 | memory[addr] = d1, memory[addr + 1] = d0 (one wide write when the engine has the 2-word port, else two writes) |
| 0 | 15 | WRD2 | two-word peer / host data flit (memory[addr] = d1, memory[addr + 1] = d0); used only when WN = 2 (DDW ≥ 64) |

engine2's host port gained a second word (`h_w2` / `h_wd2` / `h_rd2`, through the VPU memory's existing wide port, only
when DDW ≥ 64) and `start_pc`. The node agent's COPY path is now a pipeline (read issue → 2-cycle memory latency → a
CQ-entry queue → emit) with an occupancy invariant, instead of the Q6 read / wait / send state machine.

### 6.2 Unit results (`tests/test_rtl_multi_engine_r2.py`, `results/a_items/multi_engine_r2.json`)

| Measurement (1,001 words, odd on purpose) | DDW 32 (1 word / flit) | DDW 64 (2 words / flit) |
|---|---|---|
| COPY, cycles per word incl. the request | 1.011 (Q6: ~3) | **0.511** |
| COPYM to 2 destinations, cycles per word per destination | 1.005 | 0.506 |
| destination data checked word by word | yes | yes |

Also: WR2 host writes racing a WRD stream (DDW 32 and 64), data checked; two resident programs (start pcs 40 and 0)
bit-exact vs the device model. Formal: the node agent's protocol / occupancy invariants PROVEN by k-induction for
WN = 1 and WN = 2 (`results/a_items/formal/formal_node_agent.txt`, with a mutation check that the proof detects a
broken invariant).

### 6.3 OLMoE-1B-7B layer 3 on 3 engines, Q6 protocol vs R2 protocol (`results/a_items/multi_engine_e2e*.json`)

Same test as §4.1 (unmodified single-engine program, bit-exact output and whole engine-0 memory at every position).

| | Q6 doc (§4.1, old agent) | Q6 protocol, R2 RTL (DDW 32) | R2 protocol (DDW 64, COPYM, 2-word, resident, diff) | R2 protocol + expert-parallel (§6.3a) |
|---|---|---|---|---|
| cycles per decode position (positions 1, 2) | 1,312,371 | 1,101,415 / 1,101,687 | 1,030,760 / 1,030,915 | **923,353 / 923,314** |
| speed-up vs single engine (2,451,983 / 2,452,255) | 1.87× | 2.226× | 2.379× | **2.656×** |
| scaling efficiency (speed-up / 3) | 62 % | 74 % | 79.3 % | **88.5 %** |
| sum of engine busy cycles per position vs single engine | — | +10 % | +10.1 % | **+4.7 %** |
| x words broadcast / y words gathered (3 positions) | — | 294,912 / 81,216 | 294,912 / 81,216 | 110,592 / 32,544 (+ EP: 12,300 in, 24,576 back) |
| write flits / program flits / copy requests (3 positions) | — | 26,152 / 1,718 / 480 | 12,041 / 608 / 324 | 11,680 / 500 / 135 |
| START flits (engine runs) | — | 294 | 294 | 123 |
| descriptor words written | — | 3,696 | 1,196 | 677 |
| resident program hits / loads | — | 0 / 0 | 190 / 104 | 67 / 56 |
| bit-exact (output, whole memory); vs C runtime rel | yes; ≤ 1.6e-7 | yes | yes | yes; 1.2e-7 - 1.6e-7 |

### 6.3a Expert-parallel placement (`tools/vz_tp.py` option `ep`, `tests/test_multi_engine_e2e.py`, `results/a_items/multi_engine_e2e_r2_ep.json`)
The OLMoE MoE block is 8 routed slots, each `QMVD gate (idx k) → QMVD up (idx k, reuse) → SILU_MUL → QMVD down (idx k)`,
all slots sharing the gate / up scratch buffers. With `ep`, the scheduler cuts that run into one group per slot and runs
each group **unsplit on one engine** (6 slots = 2 rounds of 3 engines; the 2 remaining slots tensor-parallel). It does
not assume the pattern: it derives each group's read / write address sets and uses EP only if no group reads what an
earlier group of the batch writes (the shared scratch is private per engine, since every engine has its own memory);
inputs are copied in (x and the slot's index word, COPYM), and for every address written in the batch the last writer's
value is copied back to engine 0 — so engine 0's whole memory is again bit-exact (checked). Per position: 3 × 2 slots in
2 rounds, ~4,100 words in, ~8,200 words back, instead of 18 separate split QMVDs with broadcast + gather each.
**Why it is faster:** one engine run per slot instead of three split QMVDs, no x re-quantisation per slice (the up
projection keeps its `reuse` flag), and far fewer host round trips (123 vs 294 START flits). **Limits:** the slot →
engine assignment is static and every engine's weight port reaches every expert (testbench: each engine sees the whole
image); placing expert WEIGHTS per engine (true weight-partitioned EP) needs the routing result on the host before
dispatch — not implemented. With 8 slots on 3 engines the round structure leaves 2 slots for tensor parallelism.

**Where the remaining 20.7 % goes (positions 1, 2, R2 protocol without EP).** Sum of the engines' busy cycles (from DONE flits) is
2,699,378 per position, +10.1 % over the single engine's 2,451,983: every engine quantises its own copy of x
(per-engine activation quantisation) and pays the QMVD fill / drain once per slice. Perfectly overlapped, those busy
cycles would take 899,793 cycles; the measured 1,030,760 leaves **130,967 cycles (12.7 %)** for communication, the host
script's round trips and the segments that only engine 0 runs (attention, norms, routing). Next levers, in order of
size: per-engine x quantisation shared (quantise once, multicast the INT8 x), overlap of the broadcast with the previous
segment, and expert-parallel placement for the MoE part (done in §6.3a: 2.379× → 2.656×).

### 6.3b Seven engines (2 × 4 mesh), R2 protocol + expert parallelism (`results/a_items/multi_engine_e2e_r2_ep_7.json`)
Same layer, same tokens, same unmodified program; `tests/test_multi_engine_e2e.py::test_olmoe_layer_r2_expert_parallel_7_engines`
(`rtl/vz_multi_engine2.sv` with X 2, Y 4: node 0 host, 7 engines). Output and engine 0's whole memory bit-exact at every
position; nothing dropped; every DONE status 0.

| engines (mesh) | cycles per decode position (positions 1, 2) | speed-up vs single engine | efficiency |
|---|---|---|---|
| 1 | 2,451,983 / 2,452,255 | 1 | — |
| 3 (2 × 2), R2 + EP | 923,353 / 923,314 | 2.656× | 88.5 % |
| 7 (2 × 4), R2 + EP | **484,228 / 483,863** | **5.064× / 5.068×** | **72.4 %** |

Scheduler (3 positions): 21 EP groups (8 slots = 1 round of 7 + 1 slot tensor-parallel per position), 3 remainder groups,
0 rejected; 36,882 words copied in, 36,864 back; 189 START flits; 239,616 x words broadcast. Sum of engine busy cycles
≈ 2.65 M per position (+8.2 % over the single engine). Efficiency falls from 88.5 % to 72.4 % because the engine-0-only
segments (attention, norms, routing), the remainder slot and the host round trips do not shrink with more engines
(Amdahl), and each slice of the dense projections gets shorter relative to its fill / drain. HDL-SIM cycles, testbench
memory models, latency 0; not a hardware speed-up. Simulation 1,060 s.

### 6.4 AXI4-Lite host bridge (`rtl/vz_mesh_host_axil.sv`, `tests/test_rtl_mesh_host_axil.py`)

Register map in the RTL header and `docs/VOID_ZERO_FPGA_DEPLOYMENT.md` §2.2. VC 0 is never back-pressured (the
deadlock argument needs it), so the RX queue is protected by **driver credits**; a violation is dropped and counted,
never silent.

| Test (`results/a_items/mesh_host_axil.json`) | Result |
|---|---|
| tensor-parallel QMV + gather + SiLU driven only through AXI4-Lite | bit-exact; 2,529 AXI-Lite writes, 1,845 reads; 192 read responses through a 64-entry RX queue with max 64 outstanding; 0 dropped; DONE interrupt seen |
| contract violation: 300-word COPY to the host with a 64-entry RX queue | 88 received + 213 dropped-and-counted (= 301 incl. COPYDONE); the mesh did not block |

### 6.5 A whole model on 3 engines

`tests/test_multi_engine_full_model.py` — Qwen2.5-0.5B (24 layers, embedding, GQA + KV cache, tied LM head over 151,936
tokens), compiled from VOID LANG, run tensor-parallel with the R2 protocol on the 2 × 2 mesh (DDW 64), logits of every
position streamed engine 0 → host over the mesh. Result file: `results/full_model/qwen2_5_0_5b_multi_engine.json`.

**Result: PASS** (HDL-SIM, 2,701 s wall, 22,414,187 simulated cycles):

| Check | Result |
|---|---|
| tokens: prompt [8922, 18145], generated 3837 → next 14623 | engine = C runtime at every position |
| logits (151,936) of every position vs the single-engine device model | **bit-exact** (3/3) |
| engine 0's entire data memory (2^19 words: KV cache of 24 layers, every intermediate) after the last position | **bit-exact** |
| DONE status / refusals / dropped flits / timeout | all 0 |
| cycles per position without the logits readback (positions 1, 2) | **7,232,576 / 7,235,600** |
| single engine, default build (QWDW 256, DDW 32, AXI latency 0), same positions | 18,229,867 / 18,232,891 |
| speed-up / scaling efficiency (3 engines) | **2.52×** / 84 % |
| logits readback to the host over the mesh (151,936 words, two-word flits) | 126,637 cycles per position |
| scheduler (3 positions): split QMVDs / engine-0 segments / START flits / resident hits | 507 / 435 / 1,956 / 741 |

For context, not as a comparison of like with like: one engine with every option (QWDW 512, 8 outstanding bursts,
fused sigmoid, pipelined FMUL) needs 7.50 M cycles per position at AXI latency 100
(`results/full_model/qwen2_5_0_5b_engine_fast_build.json`) — a wider single engine reaches about the same cycle count
as three default engines. Which is cheaper in area / power is unknown without vendor synthesis (B1). Expert
parallelism does not apply (dense model). Cycles only; no tokens / s, no frequency.

## 7. Next phase (2026-12-05): streaming dispatch for Kimi (design; StreamEP archive not received)

Status: DESIGN + ARCH model; existing HDL-SIM multi-engine (VC mesh, multicast, EP placement on up to 7 engines) is
the base. The StreamEP artifact arrived without its StreamInfer code; only its stated principle (no per-layer global
barrier, separate attention / expert workers, bounded in-flight sends) is used.

**Model on real Kimi routes** (`tools/vz_ep_stream_sim.py`, `results/kimi_k31/ep_stream_sim.json`, ARCH, abstract
time): 92 MoE layers, batch 64 drawn from real routes, experts round-robin on N engines, interference as lognormal
per-task slow-down σ.

| regime | engines | streaming / barrier speed-up (8 micro-batches) σ = 0 / 0.3 / 0.6 |
|---|---|---|
| weights resident on engines | 4 | 1.17 / 1.28 / 1.46 |
| weights resident on engines | 8 | 1.27 / 1.46 / 1.69 |
| weights resident on engines | 16 | 1.38 / 1.49 / 1.59 |
| weights re-read per micro-batch | 8 | 0.33 / 0.39 / 0.49 (a loss) |

Barrier-free streaming pays on engines that keep their experts' weights (VOID hardware: SRAM / HBM per engine) and
grows with interference; when weights stream from storage, micro-batching multiplies weight reads and loses.

* Streaming dispatch: the router result of a layer is multicast as (expert, token-slot) descriptors; each engine
  that owns an expert starts that expert's QMV as soon as its weights are resident (arrival-order compute, the same
  rule as software S19b), and returns partial outputs that the host reduces in canonical order (bit-identical).
* DMA overlap: weight DMA for expert e+1 on `vz_dma_mo` while expert e computes (already shown for QMV double
  buffering, P2).
* Load balancing: Kimi's 16-of-896 routing spreads experts over engines by placement (`tools/vz_tp.py ep`); hot
  experts can be replicated (needs a measured hotness table — routing analyzer).
* Software prototype first: a thread-per-engine simulation driven by the real Kimi routes, then the RTL interface
  (descriptor FIFO + completion queue on the mesh host bridge).

### 7.1 RTL: `rtl/vz_ep_dispatch.sv` (HDL-SIM + SYNTH-EST)

Streaming dispatch queue: descriptors {expert, token slot, micro-batch tag, last} are steered to engine
(expert % N) through per-engine FIFOs; at most MAXPEND popped-but-unfinished descriptors per engine (credits = bounded
pending sends); a micro-batch completes (`mb_done`, `mb_tag`) as soon as its last descriptor was accepted and all its
descriptors are done — independently of the others (no per-layer barrier). A tag is reused only after completion.
`tests/test_rtl_ep_dispatch.py` (Verilator, real Kimi routes: 5 layers × 6 micro-batches × 2 tokens × 16 experts =
960 descriptors, engines with random ready / latency, 3 seeds): every descriptor exactly once to the right engine in
acceptance order, credits never exceeded (max 4), every micro-batch completes once and after all its pops, and
micro-batches complete while later ones are still being accepted. Yosys estimate (xcup, N 4, depth 8): 1,542 LUT,
165 FF, 8 LUT-RAM (`results/a_items/hdl/synth_xcup_vz_ep_dispatch.txt`; no place & route, no timing). Not yet
connected to `vz_multi_engine2` (next: descriptors over the mesh, completion back to the host bridge).

FORMAL (`rtl/formal/fv_ep_dispatch.ys`, `results/a_items/formal/formal_ep_dispatch.txt`): unbounded k-induction
proof, for any input and any engine that completes only work it holds, that the credit counter equals an independent
shadow count, credits never exceed MAXPEND, no FIFO over/underflow, no write into a full FIFO, `err` never rises and
`mb_done` fires only for a closed micro-batch. PROVEN in 2 s; three mutants (credit gate removed, back-pressure
removed, counter not incremented) each make the proof FAIL. Not covered formally: tag-level ordering (the mutant
"reuse a tag before completion" is not caught by these properties; it is covered by the HDL-SIM test only).
Note: an earlier commit used `int'()` index casts that yosys 0.33 cannot parse; replaced by `{NB'(e), rp}` index
concatenation, re-linted (Verilator -Wall clean), re-simulated and re-synthesised (numbers above are from the fixed RTL).
