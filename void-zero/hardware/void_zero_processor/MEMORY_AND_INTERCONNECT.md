# VOID ZERO PROCESSOR — Memory and interconnect

## 1. Memory hierarchy (VZP-2 proposal; parts marked built are HDL-SIM)

| Level | Size (VZP-2 proposal) | Technology | Built? |
|---|---|---|---|
| Engine registers / activation buffer / tile banks | per `vz_tile` / `vz_qmv_unit` parameters | SRAM macros (behavioural `vz_sram_wrap` today) | RTL exists (behavioural arrays) |
| Engine data memory | 2^AW words (AW = 16 in tests → 256 KiB) | SRAM + SECDED (`vz_mem_ecc` unit exists) | behavioural in engine2 |
| Cluster L2 scratch (shared by 4 engines) | 2–4 MiB (proposal) | SRAM macros + ECC | not built |
| CPU SRAM | 64 KiB, SECDED, patrol scrubbing | `vz_mem_ecc` SCRUB = 1 | **built + tested in the SoC** |
| Boot ROM | 64 KiB | mask ROM | built (behavioural) |
| DRAM | 32 GB LPDDR5X on the module, 128-bit | licensed controller + PHY | not built |
| Storage | 2 × NVMe (e.g. 2 TB + 4 TB) on the motherboard | PCIe Gen4 ×4 each | not built |

Why LPDDR5X on the module and not DIMM slots: the per-token weight stream is bandwidth-bound (§3 of
`AI_PROCESSING_ENGINE.md`). A 128-bit LPDDR5X-8533 gives 136.5 GB/s from 32 GB (arithmetic, JEDEC data rate). Two
DDR5-5600 SODIMM channels give 2 × 8 B × 5600 MT/s = 89.6 GB/s; that is expandable but slower and needs a wider
socket. The project target "24 GB RAM + 5 TB SSD" fits: 32 GB on module, SSD on the board. Large models (Kimi) keep
streaming experts from NVMe, as the software already does (`docs/VOID_ZERO_MEMORY_ENGINE.md`). Two PCIe Gen4 ×4 SSDs
add up to two times the per-drive sequential read rate (drive datasheet; not measured here).

ECC: SECDED on every on-chip SRAM. SoC test `test_3_ecc` showed three things: a single flipped bit was repaired by
the scrubber with the job still bit-exact; a double flip gave a load access fault that the firmware caught and
counted; uncorrectable words are never written back. LPDDR5X link ECC and on-die ECC come with the DRAM / IP.

## 2. Memory controller interface
* Engines already have AXI4 masters: a 256- or 512-bit weight read port and a 32/64-bit data port, multi-outstanding
  (`vz_dma_mo`, QOUTS up to 8). VZP-0 exposes them per engine at the SoC boundary, in the `mem_clk` domain.
* VZP-2 adds an AXI interconnect: 8 engines + CPUs → the memory controller's AXI ports. QoS is needed so that weight
  streams do not starve CPU refills (not built).
* The memory controller + PHY is **licensed IP** (Synopsys, Cadence, and others publish LPDDR4/5 PHYs for 28 nm-class
  nodes; prices are quote-only). It is not written in this project: DRAM training, timing and PHY are analog/mixed
  work outside what can be verified here.

## 3. Interconnect (existing, reused)
* `vz_mesh_vc` + `vz_mesh_router_vc`: 2-D mesh, XY routing, 128-bit flits (1 or 2 data words per flit), 2 virtual
  channels.
* Deadlock freedom: VC 0 (responses / data) never waits; VC 1 (requests) depends only on VC 0. Proved by the channel
  dependency graph tool and formal properties (`rtl/formal/fv_mesh_vc*.ys`).
* Area (SYNTH-EST sky130, one router of a 3×3 mesh): **121,009 µm²**, 11,326 cells, 2,672 flip-flops.
* Bandwidth per link (ARCH-MODEL): one 128-bit flit per cycle = 16 B/cycle, of which 4–8 B are data (WN = 1 or
  2). At 500 MHz that is 2–4 GB/s of payload per link. The mesh carries control, activations and partial sums; weights
  come straight from DRAM through each engine's own AXI port and do not cross the mesh. This is why the narrow payload
  is acceptable. Activation exchange per token is kilobytes (e.g. Qwen2.5-0.5B hidden 896 × 4 B).
* Host bridge (existing): **382,649 µm²** in sky130 (SYNTH-EST), dominated by its 64 + 16 × 128-bit queues built
  from flip-flops. In silicon these become SRAM.

## 4. Scaling the interconnect
* 3×3 mesh (8 engines + host node) for VZP-2. XY routing scales to 4×4 (15 engines) with the same router.
* Beyond one die: a bridge node per chiplet, same flit format, with a die-to-die PHY (licensed). The flit header has
  4-bit x / y fields, which limits a mesh to 16 × 16 nodes (256). Beyond that, the format needs a version bump. That
  is a VZX-H/RTL change, not done.
