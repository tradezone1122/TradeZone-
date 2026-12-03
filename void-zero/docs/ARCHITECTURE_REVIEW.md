# VOID ZERO — Architecture review (ASIC perspective)

Status: **REVIEW of the RTL as it exists in this repository** (H1–H9). Every number below is one of:

* **HDL-SIM**: an RTL clock-cycle count from Icarus Verilog simulation (`tests/test_rtl_engine.py`,
  `results/h2_h9/rtl_test_results.json`), or from the cycle model `tools/vz_vpu.py vpu_cycles`, which the RTL
  matches cycle for cycle (checked in `test_h3_vpu_all_ops_and_errors`). No clock frequency is measured.
* **SYNTH-EST**: a Yosys `synth_xilinx` cell count (`results/phase17/hdl`, `results/h2_h9/hdl`). These are not
  placement, routing or timing closure.
* **ARITH**: arithmetic from model dimensions (`results/s5/kimi_adapter_report.json`, the OLMoE / Qwen configs).
* **MEASURED-CPU**: measured on this container's CPU (for example `results/membw.txt`, 42.7 GB/s read with
  4 threads). This is not a VOID hardware number.

Nothing here is a hardware measurement. Where a defect was found, the "Fix" line says whether it was fixed in this
session (compatible change) or left as an open architectural item, recorded in `docs/FINAL_ROADMAP.md`.

## Block inventory (what the RTL is today)

| Block | File | Function | Verified by |
|---|---|---|---|
| Q4 QMV lane / tile | `rtl/vz_qmv_lane.sv`, `vz_tile.sv` | 64-element Q4 groups × int8 activations, fp32 epilogue | phase 17 tests, formal per element (H9) |
| Q8 lane (H2) | `rtl/vz_q8_lane.sv` | bit-plane int8×int8 dot, 2 stages | 400 groups exact (100 real OLMoE Q8), formal per element |
| FP32 lane (H2) | `rtl/vz_fp32_lane.sv` | fp32 dot (router / small matrices) | bit-exact vs model, real router rows |
| VPU (H3) | `rtl/vz_vpu.sv` + generated microcode | 16 scalar fp32 vector ops (exp, rsqrt, recip, sigmoid, silu, reductions) | bit-exact, ≤ 1.3 ulp |
| Attention engine (H4) | `rtl/vz_attn.sv` | one head: QKᵀ, softmax, ·V by issuing VPU commands | bit-exact, rel 1.7e-7 vs f64 |
| MoE engine (H5) | `rtl/vz_moe.sv` | softmax or sigmoid+bias gating, top-k (E ≤ 1024, k ≤ 31), renorm, scale, combine | bit-exact, ids = independent selection |
| Sequencer (H6) | `rtl/vz_engine.sv` | VZX-H 128-bit program: VPU / ATT / ROUTE / COMB / NORM | bit-exact; real VZX program vs C runtime |
| DMA (H7) | `rtl/vz_dma.sv` | AXI4 master, INCR bursts ≤ 16, 4 KB rule, error reporting | random-latency slave, 0 violations; AXI properties PROVEN |
| NoC (H8) | `rtl/vz_mesh_router.sv`, `vz_mesh.sv` | 2-D mesh, XY routing, round-robin | 2×2..4×4 traffic; 6 router positions PROVEN |
| Ring NoC (phase 17) | `rtl/vz_noc_ring.sv` | ring of tiles | phase 17 tests |

## 1. Are the processing units independent and scalable?

**Partly.** The QMV tile, the Q8/FP32 lanes and the DMA are self-contained (each has its own command interface
and no global state), and they are parameterised (lanes, NE, MAXB, LAW). The weakness is the **VPU-centred
engine**: ATT, ROUTE, COMB and NORM are all macro-sequencers that issue commands to **one scalar VPU** (one
fp_mul and one fp_add per cycle, HDL-SIM), so they do not run concurrently with each other. They also share one
flop-based data memory (`AW = 12`, 16 KB).

Scaling today means replicating whole engines, one per tile cluster, not widening one engine.

**Fix:** none in this session (an architecture change, see §7 and §12). Replication works without RTL changes,
because each engine instance is independent.

## 2. Can the NoC connect a large number of tiles?

* **Ring (phase 17):** SYNTH-EST 30,553 cells and 2,785 FDCE for the configuration synthesised. Hop count grows
  as O(N), and bisection bandwidth is two links whatever N is. Fine for 4–8 tiles, not for hundreds.
* **Mesh (H8, new):** XY routing, 5-port routers, O(√N) hops, bisection grows with √N. HDL-SIM:
  * 2×2, 3×3 and 4×4 under random traffic with back-pressure: delivery exactly once, per-flow order kept.
  * Minimum latency = hops + 1 cycles.
  * Mis-addressed packets are dropped and counted.
  * Formal (H9): occupancy bound, packet conservation, XY port choice and no output off the mesh edge are PROVEN
    for corner, edge and interior router positions.

**Limits that remain:**

* **No virtual channels.** XY routing is deadlock-free for one message class. Request/response traffic needs two
  VCs, or separate meshes, to avoid protocol deadlock.
* **Small router buffers.** One FIFO per input port.
* **Narrow coordinates.** X/Y coordinates are parameter widths (≤ 16×16 as instantiated in the tests).

**Verdict:** the mesh is the scalable choice. The ring stays for small FPGA builds.

## 3. Does the memory provide enough bandwidth?

Decode is weight-bandwidth bound. ARITH, bytes read per generated token at T = 1:

| Model | Weights read per token | Bound at 42.7 GB/s (MEASURED-CPU host) | Bound at 460 GB/s (one HBM2e stack, ARITH) | Bound at 3.35 TB/s (H100 HBM3 spec, ARITH) |
|---|---|---|---|---|
| Qwen2.5-0.5B Q4 | ≈ 0.28 GB (VZM size) | ≈ 150 tok/s | ≈ 1,600 tok/s | — |
| OLMoE-1B-7B Q4 (1.3 B active) | ≈ 0.75 GB | ≈ 57 tok/s | ≈ 610 tok/s | — |
| Kimi K3.1 MXFP4 routed experts | 25.8 GB (`kimi_adapter_report.json`) | ≈ 1.7 tok/s | ≈ 17.8 tok/s | ≈ 130 tok/s |

These are upper bounds from bandwidth alone, not performance claims.

The on-chip side is the real gap. VZX-H addresses are **16 bits (64 Ki words = 256 KB)**, and the engine memory
is 16 KB of flops. A Kimi expert (MXFP4, 7168 × 2048 × 3 ≈ 22 MB) must therefore stream through the DMA into the
QMV tiles. It can never be resident.

**Verdict:** the bandwidth needed is set by the model (25.8 GB per Kimi token). Only HBM-class memory gives
interactive Kimi speed. The current RTL has the right structure for streaming (DMA plus QMV), but the DMA is a
32-bit AXI master, one burst outstanding, and moves at most 4 bytes per cycle (HDL-SIM, reads). That is far below
an HBM pseudo-channel (32–64 B per cycle).

**Fix (open):** a 256/512-bit AXI DMA with several outstanding bursts.

## 4. Are compute units balanced with memory?

Phase 17 tile: 4 lanes × 64 MAC per group step. That is 256 MAC per cycle against 128 B of Q4 weights per cycle,
so **2 MAC per weight byte**. This is exactly the arithmetic intensity of Q4 GEMV at T = 1 (2 weights per byte,
1 MAC each), so at decode the tile is balanced if it gets 128 B per cycle per tile.

At T > 1 (batching, prefill) the tile becomes compute-bound, which is the right direction.

The **non-GEMV work is unbalanced**: softmax, norms, routing and attention all run on the scalar VPU (§7).

## 5. Is there a data-movement bottleneck?

Yes, two:

1. **The DMA:** 32-bit, one outstanding burst, at most one write beat every 2 cycles (HDL-SIM, by design).
2. **Attention K/V traffic through the VPU memory.** Each DOT reads one K row at 2 reads per element
   (HDL-SIM cycle model: 2 + ucode + 1 per element).

The engine has **no double buffering**: the DMA and the engine share the memory port while idle. Overlapping
transfer and compute needs ping-pong buffers.

**Fix (open):** listed in §12.

## 6. Will MoE routing become a bottleneck?

**Yes, at Kimi scale, with the current top-k.** HDL-SIM, `test_h5_kimi_scale_routing` (E = 896, k = 16, sigmoid
plus bias):

* **74,703 cycles per routing decision**, of which 45,954 are VPU gating and the rest the top-k scan. The scan
  costs 2·E·k = 28,672 cycles plus write-back.
* OLMoE geometry (E = 64, k = 8): **4,479 cycles**.
* ARITH: Kimi has 92 MoE layers, so about **6.9 M cycles per token** for routing alone. At an assumed 500 MHz that
  is 13.7 ms per token, an assumption and not a measurement.

The top-k is a sequential k-pass scan, and sigmoid/exp run on the scalar VPU.

**Fix done in this session (compatible):**

* The engine limit was raised from E ≤ 64, k ≤ 8 to **E ≤ 1024, k ≤ 31**. Before, a Kimi router could not be
  expressed at all.
* Kimi's 896 experts are tested bit-exact.
* The VZX-H encoding of ROUTE is unchanged (bit 5 of `sub` is reserved and must be 0), so old programs still run.

**Fix (open):** a parallel top-k (a bitonic or tournament tree over 16–32 keys per cycle) reduces 2·E·k to
roughly E/16 + log terms. A SIMD VPU (§7) handles the gating.

## 7. Is the attention design suitable for modern models?

**Functionally yes, for performance no.**

* **Functionally:** `vz_attn` computes one head exactly: softmax with max subtraction, rel 1.7e-7 vs f64.
  * The VZX v2 software stack also has MLA (latent KV), sparse DSA attention and linear / gated-delta attention
    (S4); these were not added to the RTL.
  * Kimi's attention types are covered in software and in the adapter only.
* **Performance (HDL-SIM cycle model):** about **11.5 cycles per (n·D)** per head.

| Head | Cycles |
|---|---|
| n = 128, D = 64 | 97,639 |
| n = 1024, D = 128 | 1,502,119 |
| n = 4096, D = 128 | 6,008,743 |

  At OLMoE's 16 heads and n = 1024 that is about **24 M cycles per layer per token**. This is unusable for long
  context.
* GQA is handled by the program, which issues one ATT per query head over a shared K/V.
* No flash-style tiling and no KV paging in the hardware: KV paging is in the runtime (10E-2), not in the RTL.

**Fix (open):**

* Run QKᵀ and P·V on the QMV / MAC array, which is built for dot products (one head at D = 128 is a
  [n × 128] × [128] GEMV).
* Keep only the softmax on a **SIMD VPU** (8–16 fp32 lanes).
* Add an online-softmax (flash) streaming mode so K/V never have to be resident.

## 8. Is there enough low-precision support?

| Format | Software (C runtime) | RTL |
|---|---|---|
| Q4 (group 64, fp scale) | yes | yes (QMV lane, formal per element) |
| Q8 | yes | yes (H2 lane, formal per element) |
| FP32 | yes | yes (H2 lane, VPU) |
| MXFP4 (OCP, E8M0 block scale) | yes (S3) | **no** |
| BF16 / FP16 | conversion only | **no** |
| FP8 (E4M3 / E5M2) | no | **no** |

Kimi ships MXFP4 experts (S5). On the current RTL they would have to be repacked to Q4 (the repack is tested in
S5, but it is a different numeric format).

**Fix (open):**

* An MXFP4 decode stage in front of the Q4 lane. The E2M1 magnitudes are {0, 0.5, 1, …, 6}, i.e. integers × 0.5,
  so it is a small LUT into the existing int8 multiplier.
* E8M0 is an exponent add in the epilogue.
* BF16 activations: a converter at the tile input.

## 9. Can the hardware sequencer control all the units?

**No.** `vz_engine` (VZX-H) controls the VPU, ATT, ROUTE, COMB and NORM. It does **not** issue QMV tile commands
or DMA descriptors, and it has no loop or branch instructions. The host (or a future control CPU) still
orchestrates: DMA in, tile GEMV, engine program, DMA out.

The translator `vzx_to_h` maps MAP / NORM (rms) / SROUTE to VZX-H. It **reports** unsupported ops (for example
CLIP, and QMV-based ops); it does not drop them silently.

**Fix (open):**

* Add `QMV` and `DMA` VZX-H ops, which reuse the existing tile command register map in `rtl/vz_axi_tile.sv`.
* Add `WAIT` / scoreboarding so DMA, tile and VPU can overlap.
* Add a counted loop instruction so the program size does not grow with n_layers.

## 10. Can the current ISA support larger models?

* **VZX (the software ISA, v1/v2):** yes. Register sizes are 32-bit and tensors are named; Kimi's ops are expressed
  at metadata level (S5), including MLA, sparse attention, sigmoid routing and shared experts.
* **VZX-H (hardware):** not yet.
  * 16-bit addresses and lengths: 256 KB space, n ≤ 65,535.
  * No 64-bit external addressing (the DMA has 32-bit AXI addresses, i.e. 4 GB).
  * 1,024 experts max.

  Kimi's weights (1,560 GB) and a 1 M-token KV cache (71 GB) need 40+ bit external addresses.

**Fix (open, compatible):** VZX-H v2 with a 256-bit instruction, or a prefix word, carrying 48-bit external
addresses. The 128-bit form stays decodable as "v1".

## 11. Can this move to an ASIC?

**Not as is.** The RTL is synthesizable and lint-clean, but it is FPGA-oriented:

* **Memories:** the memories are behavioural arrays. On FPGA, Yosys maps the VPU data memory to block RAM
  (SYNTH-EST, `results/h2_h9/hdl`: `vz_vpu` at AW = 10 is 6,567 cells with 3 RAMB36E2 and 2 DSP48E2; `vz_engine`
  is 6,320 cells). The router FIFOs and the engine instruction memory stay in flops (1,280 FDRE per router). An ASIC
  needs SRAM macros from a memory compiler for all of them.
* **Area surprise found and fixed:** the mesh router's round-robin used `(rr + k) % 5` on 32 bits, which
  synthesised 25 dividers (176,300 cells). Rewritten as a 4-bit add/subtract with the same behaviour: **5,301
  cells, 33× smaller**, tests and formal re-run (all 6 router positions PROVEN again).
* **FP32 lane synthesis:** Yosys runs out of memory on the NE = 4 lane. That was 12.8 GB for the original loop-based
  adder tree, and the generate-tree rewrite (functionally identical, tests PASS) still fails under 6 GB and 9 GB caps.
  NE = 1 and NE = 2 synthesise (1,790 and 3,456 cells). The NE = 4 result is recorded as FAILED (tool memory); the
  ≈ 6.8 k-cell figure is an extrapolation only.
* **Timing:** fp32 add and multiply are single-cycle combinational (`rtl/vz_fp32.svh`). At ASIC clocks of 1 GHz or
  more they need 3–4 pipeline stages, and the VPU microcode scheduler must handle the latency.
* **Asynchronous reset everywhere:** acceptable, but needs a reset-synchroniser strategy.
* **No DFT:** no scan chains or BIST.
* **No clock-domain crossings defined:** a single clock everywhere.
* **No power intent (UPF):** no power gating of idle tiles.
* **No PCIe / HBM PHY or controller:** these are hard IP (purchase or license, blocker B7).
* **Formal coverage** is limited to the mesh router, the DMA AXI properties and per-element lane equivalence.
  The VPU and engine are checked by simulation only.

**Verdict:** the architecture can be ported (no FPGA primitives are instantiated directly). ASIC readiness needs the
items above, an SRAM compiler, a PDK and a foundry agreement (B7, which needs approval).

## 12. What changes are needed to scale VOID to a multi-unit AI processor?

In priority order. **Status update:** see `docs/REPORT_ARCHITECTURE_COMPLETION.md` (A1 DONE, A5 DONE; A2, A4, A6, A7 PARTIAL; A3 NOT DONE; A8 BLOCKED). The text below is the original review.

1. **SIMD VPU (8–16 lanes)** and **pipelined fp units**. These fix §7 and part of §6, and are needed for ASIC
   timing anyway.
2. **Attention on the MAC array.** QKᵀ and P·V become GEMVs on the QMV / Q8 tiles, with online softmax streaming.
3. **Parallel top-k unit.** Kimi routing drops from 2·E·k ≈ 28.7 k cycles to about 100.
4. **Wide multi-outstanding DMA** (256–512 bit), with double-buffered tile memories.
5. **VZX-H v2:** QMV / DMA / WAIT / LOOP ops and 48-bit external addresses. The sequencer then drives a whole layer
   without the host.
6. **Mesh with two virtual channels** (request / response) and larger buffers. Cluster = {sequencer, SIMD VPU,
   N QMV tiles, DMA}; clusters on the mesh; experts assigned per cluster (the S2 expert-parallel simulator already
   models this placement).
7. **Low-precision decode:** MXFP4 / FP8 front-ends to the int8 MAC, and BF16 activation conversion.
8. **ASIC infrastructure:** SRAM macros, DFT, UPF, CDC, and HBM / PCIe IP.

## Defects found and how they were handled

| Defect | Severity | Handling |
|---|---|---|
| MoE engine limited to E ≤ 64, k ≤ 8 (Kimi impossible) | high | **fixed** (E ≤ 1024, k ≤ 31), compatible encoding, Kimi-scale test |
| Top-k is a sequential 2·E·k scan | high (Kimi) | documented, measured (HDL-SIM), open item §12.3 |
| Scalar VPU runs attention at ~11.5 cycles per n·D | high | **fixed (A1)**: SIMD VPU 0.16 cycles per n·D (L16), bit-exact |
| 16-bit VZX-H addresses | high (large models) | **fixed (A5)**: VZX-H v2, 48-bit external addresses |
| Sequencer cannot drive QMV / DMA | medium | **fixed (A5)**: `vz_engine2` QMVD / DMAD; full OLMoE layer in HDL-SIM |
| No MXFP4 / FP8 / BF16 in RTL | medium (Kimi) | **partial (A7)**: decoder exhaustive-verified, not wired into the datapath |
| Ring NoC does not scale | medium | **mesh added** (H8, formal) |
| Flop memories, single-cycle fp | ASIC blocker | documented, §11 |
| Mesh router `% 5` arbiter = 176 k cells | high (area) | **fixed** (5.3 k cells), same behaviour, re-verified |

No architectural defect is hidden by a software workaround. The runtime runs these models on the CPU backend, which
is not a statement about the RTL.
