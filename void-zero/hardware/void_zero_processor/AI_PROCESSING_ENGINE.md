# VOID ZERO PROCESSOR — AI processing engine and the "VOID units"

## 1. The engine is the existing `engine2` (not redesigned)
`rtl/vz_engine2.sv` and its units are the compute element of every VZP generation:

| Unit | File | Function | Verification |
|---|---|---|---|
| sequencer | `vz_engine2.sv` | VZX-H v2 instructions, resident programs | HDL-SIM + FORMAL |
| QMV | `vz_qmv_unit.sv`, `vz_qmv_lane.sv`, `vz_q8_lane.sv`, `vz_mx_lane.sv`, `vz_tile.sv` | quantized matrix-vector (Q4 / Q8 / MXFP4 / BF16), 256- or 512-bit weight port, multi-outstanding | HDL-SIM bit-exact vs device model; FORMAL on lanes and MX lane |
| VPU SIMD | `vz_vpu_simd.sv` (+ microcode) | element-wise ops, norms, SiLU / GELU / tanh, softmax parts | HDL-SIM + FORMAL (control) |
| attention | `vz_attn2.sv` | MAC attention | HDL-SIM + FORMAL |
| MoE routing | `vz_moe.sv`, `vz_topk_radix.sv` | top-k (incl. sigmoid routing for many-expert models) | HDL-SIM, top-k FORMAL |
| DMA | `vz_dma_mo.sv`, `vz_dma_w.sv` | multi-outstanding AXI reads, 256-bit general DMA | HDL-SIM + FORMAL |
| node agent | `vz_engine2_node.sv` | mesh messages: WR, IWL / IWH, START, RD, STAT, COPY, COPYM, WR2 | HDL-SIM; deadlock freedom FORMAL |

Data types and quantization supported in RTL: Q4 (group 64), Q8, MXFP4, BF16, F32 accumulation. These are exactly
the VZM dtypes (F32 / Q8G64 / Q4G64 / MXFP4), so the model format is unchanged.

Measured (HDL-SIM, `docs/VOID_ZERO_HARDWARE_READINESS.md` §3): one Qwen2.5-0.5B token = **6,986,909 engine cycles**
on one engine (512-bit port, 8 meta per write). QMV consumes **42.9 weight bytes per cycle**, and QMV is about 93 % of
the token.

## 2. Area of the existing units (SYNTH-EST, sky130 cells, small test size)
`tools/synth_sky130.sh` (Yosys + ABC on `sky130_fd_sc_hd` typical corner), small parameters as in `rtl/synth_a.sh`.
Buffers are flip-flops at this size, so these numbers overstate logic and are not an engine at product size. Consequence for the test chip: a 10 mm² MPW fits the control CPU + one engine only after its buffers are mapped to SRAM macros and reduced in size:

| Unit (parameters) | sky130 cell area | Status |
|---|---|---|
| `vz_qmv_unit` (LANES 2, BANK_AW 8) | 7,735,340 µm² (7.74 mm²), 836,292 cells, **189,409 flip-flops** | done (≈ 31 min); separated in `QMV_MEMORY_AREA_STUDY.md`: 92 % is flip-flop memory; the SRAM version (`MEM = 1`) is 2.71 mm² in IHP 130 nm (cells + macros) |
| `vz_vpu_simd` (L 2, AW 8, DMAX 16) | 665,194 µm² (0.67 mm²), 83,351 cells, 10,494 flip-flops | done |
| `vz_mesh_router_vc` (router of a 3×3 mesh) | 121,009 µm², 11,326 cells, 2,672 flip-flops | done |
| `vz_mesh_host_axil` (X 2, Y 2) | 382,649 µm² (queues as flip-flops) | done |

## 3. Engine sizing for VZP-2 (ARCH-MODEL; arithmetic on HDL-SIM cycles + stated clock assumptions)

| Clock (assumption) | weight demand per engine | engines one LPDDR5X-8533 ×128 (136.5 GB/s) can feed | Qwen2.5-0.5B tokens/s per engine if memory keeps up |
|---|---|---|---|
| 250 MHz | 10.7 GB/s | 12.7 | 35.8 |
| 500 MHz | 21.5 GB/s | 6.4 | 71.6 |
| 1 GHz | 42.9 GB/s | 3.2 | 143 |

These are projections, not measurements: no clock frequency has been achieved (no P&R), and the 42.9 B/cycle
was measured against a memory model with no DRAM refresh / bank conflicts. **VZP-2 uses 8 engines.** That is enough
to saturate one LPDDR5X interface at about 400 MHz or above. The extra engines also hold more resident weights and
KV cache in their SRAM, which reduces DRAM traffic. Comparisons with GPUs are not made (no fair benchmark exists).

## 4. VOID units: logical vs physical (directive §4)
The project's "1600 units" are **logical workers**: `docs/VOID_MASSIVE_PARALLEL_ARCHITECTURE.md` §2 defines a
virtual worker as several logical workers time-multiplexed on one physical unit. **There are not 1600 cores.**

| Level | VZP-0 (built, HDL-SIM) | VZP-1 test chip | VZP-2 | later (chiplets) |
|---|---|---|---|---|
| physical engines | 3 | 1–2 | 8 (2 clusters × 4) | 16–64 per package, bounded by DRAM interfaces |
| VPU lanes per engine | L = 16 | 8–16 | 16 | 16–32 |
| logical workers per engine (software) | any | any | 200 → 1600 total | 10,000–100,000+ total |

How tasks are distributed:
* **Within an engine**, logical workers are run-queue entries; the engine executes one program at a time
  (VZX-H resident programs + START).
* **Across engines**, the work splits by tensor parallelism (rows of a matrix per engine, then a mesh gather — the
  VZP-0 test job does this), expert parallelism (`vz_ep_dispatch`), or pipeline stages.
* **Across clusters**, the hierarchical topology that ARCH-SIM found best (efficiency 0.90 / 0.81 / 0.50 at 256 /
  512 / 1600 logical units) is used.

Communication: the mesh. Requests travel on VC 1 and responses / data on VC 0 (VC 0 is always consumed, so there is
no deadlock), with COPYM multicast for shared activations.

Effect of scaling on power and heat:
* Engine power scales with the number of *active* engines × clock × activity.
* DRAM I/O power scales with bytes moved. For decode this is fixed by the model (Q4 weights read once per token), so
  more engines do not raise DRAM power, but raise logic power.
* Idle clusters are clock-gated (implemented: `vz_sysctl` CTRL[0]); power-gating needs UPF + PDK switch cells (not
  done).
* Logical-worker counts cost no silicon: 100,000 logical workers on 8 engines cost only scheduler memory and switch
  overhead. ARCH-SIM measured 22–29 % overhead going from 1600 logical to 16–256 physical.
