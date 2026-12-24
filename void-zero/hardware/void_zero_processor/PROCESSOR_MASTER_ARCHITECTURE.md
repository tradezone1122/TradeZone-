# VOID ZERO PROCESSOR — Master architecture

Drawings: `diagrams/processor_block_diagram.svg`, `diagrams/die_floorplan.svg`, `diagrams/unit_scaling.svg`.
Audit and gaps: `00_AUDIT_AND_GAPS.md`.

## 1. Three generations, one architecture

| Name | What it is | State |
|---|---|---|
| **VZP-0** (SoC v0) | control CPU + boot ROM + ECC SRAM + interrupt / system controllers + **existing** bridge + 2×2 mesh with 3 `engine2` | **HDL-SIM**, tested (`tests/test_hw_soc.py`) |
| **VZP-1** (test chip TC1) | VZP-0 shrunk to fit a multi-project-wafer slot (1–2 engines, small SRAMs); memory port to an FPGA on the test board | PROPOSAL (`FABRICATION_TECHNOLOGY_COMPARISON.md`) |
| **VZP-2** (product module) | 8 engines in 2 clusters, control CPU, 4 application cores, LPDDR5X 128-bit on module, PCIe Gen4 ×16, security engine; socketed module | PROPOSAL |

The software contract is the same in all three: VOID LANG → voidc → VZX (VOID ISA) → VZX-H programs → engine2
instructions, loaded and started through mesh flits (`rtl/vz_engine2_node.sv` protocol). VZP-0 already runs that
contract with the host role played by on-chip firmware instead of a PC testbench.

## 2. Components (directive §3) and where each one stands

| § | Component | VZP-2 design | Built / reused |
|---|---|---|---|
| A | General-purpose CPU | (a) **control CPU** `vz_rv32_core` (RV32I + Zicsr, M-mode): boot, power, cluster driver, interrupt service; (b) **application cluster** 4× RV64GC with MMU running Linux + the VOID platform | (a) **new, HDL-SIM**; (b) not built: an open-source Linux-capable core, after licence review (`CPU_ARCHITECTURE.md` §3) |
| B | VOID AI Processing Engine | `engine2` per mesh node: QMV (Q4 / Q8 / MXFP4 / BF16), VPU SIMD, attention, MoE top-k, DMA | **existing, HDL-SIM + FORMAL** |
| C | VOID Intelligence Controller | v0: firmware on the control CPU (job queue, response credits, completion via interrupts); VZP-2: hardware task queue + `vz_task_pull` work stealing, the Intelligence Engine's scheduler on the application CPU | firmware **HDL-SIM**; `vz_task_pull` exists (HDL-SIM); hardware queue not built |
| D | VOID Interconnect | VC mesh, XY routing, 128-bit flits, 2 virtual channels (requests / responses), multicast COPY | **existing**, deadlock freedom proved |
| E | Memory controller | LPDDR5X 128-bit controller + PHY (licensed IP); per-engine AXI masters already exist | engine side **existing**; DRAM side licensed (not built) |
| F | Cache hierarchy | engine-local SRAM banks (existing), cluster L2 scratch (proposal), CPU: no cache in v0 | partial |
| F | DMA | `vz_dma_mo` / `vz_dma_w` inside engine2 | **existing** |
| F | I/O controller | PCIe Gen4 ×8 host/peer + 2× ×4 NVMe, QSPI, UART, JTAG, I2C / SMBus | v0: flash port + debug port **HDL-SIM**; PHYs licensed |
| F | Interrupt controller | `vz_irq_ctrl` (level + edge-latched sources) | **new, HDL-SIM** |
| F | Security engine | secure-boot signature check, key store (OTP), debug lock, model-image hash | not built; v0 has an image checksum only |
| F | ECC | SECDED on CPU SRAM (integrated) and engine memories (unit exists) | **existing + integrated** |
| F | Power management | cluster clock gating, software power-up sequence, VID request to the regulator | **new, HDL-SIM** (clock gate is a behavioural ICG model) |
| F | Thermal monitoring | thresholds, hysteresis, throttling, critical trip pin, interrupt | **new, HDL-SIM**; the sensor itself is analog hard IP |
| F | Boot controller | boot ROM → image header / checksum in flash → power-up → job | **new, HDL-SIM** (firmware) |

## 3. Single die vs chiplets (directive §3 "do not assume one chip")

| Option | For | Against | Decision |
|---|---|---|---|
| Single SoC die | one package substrate, lowest latency between CPU and engines, cheapest at prototype scale | die size grows with engines; one defect kills the die | **VZP-1 and VZP-2** |
| CPU die + engine chiplets | scale engines by adding chiplets; mix nodes (I/O on older node) | die-to-die PHY IP (UCIe class), advanced packaging cost, far more expensive verification | later generation (> 16 engines) |
| Separate engine chip on a PCIe card | simplest for a host PC | is the "GPU card" form the directive rejects | rejected |

Reasoning in numbers: one engine consumes 42.9 weight bytes per cycle (HDL-SIM, `docs/VOID_ZERO_HARDWARE_READINESS.md`
§3). A 128-bit LPDDR5X-8533 interface delivers 8533 MT/s × 16 B = 136.5 GB/s (arithmetic). That feeds about 6
engines at 500 MHz, or 3 at 1 GHz. More engines than that only help when the weights are reused from on-chip SRAM:
batching, or a model slice resident per cluster. So 8 engines on one die is matched to one LPDDR5X interface.
Chiplets become worth it only when there is more than one DRAM interface to feed.

## 4. How the parts work together (one inference token, VZP-2)
1. The application CPU (Linux, VOID platform) has a prepared model (VZM) and a VZX program
   (`tools/vz_orchestrator.py`, `tools/voidc`).
2. The runtime lowers VZX to VZX-H programs per engine and partitions the weights (tensor- or expert-parallel; the
   existing multi-engine tests use both).
3. Programs and descriptors go to the engines as mesh flits (IWL / IWH / WR2), through the host bridge. In VZP-0 the
   control CPU firmware does exactly this from a job image.
4. Engines stream weights from DRAM through their AXI masters (QMV, Q4 / MXFP4), compute, and exchange
   partial results over the mesh (COPY / COPYM, no host copy). Each signals DONE, and the bridge raises an interrupt.
5. The intelligence controller (firmware / runtime) starts the next stage. The thermal controller can throttle the
   cluster clock at any time without corrupting results; `test_2_thermal_throttle_and_trip` checks this bit-exactly.

## 5. Address map (VZP-0, implemented)
See `rtl/vz_soc_top.sv` header: ROM `0x0000_0000`, ECC SRAM `0x1000_0000`, boot flash `0x2000_0000`, bridge
`0x3000_0000`, IRQ `0x4000_0000`, system controller `0x4000_1000`, debug `0x4000_2000`; anything else → access fault.

## 6. Security architecture (proposal; not built)
* Boot ROM is immutable. The boot image carries a signature, checked against a public-key hash in on-chip OTP
  before any other code runs. v0 has only a 32-bit checksum, and it detects corruption only (tested).
* Debug (JTAG) stays locked until the image is verified, or a debug certificate is presented.
* Model images are hashed (SHA-256) by a hardware hash block before engines load them. This matches the platform's
  existing model checksum verification (`m.verify()`).
* No network stack on the control CPU. The 2.5 GbE port belongs to the Linux side, under the platform's offline
  policy.
