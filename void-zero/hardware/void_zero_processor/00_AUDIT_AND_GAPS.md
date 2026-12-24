# VOID ZERO PROCESSOR — Audit of the existing project and gap report (2026-12-24)

Written **before** any processor design work, as the directive asked. Scope: everything in this repository
that could become part of a physical VOID ZERO processor. Nothing listed here was changed by this phase. The new
hardware lives in `hardware/void_zero_processor/` and only *instantiates* the existing RTL.

Labels used throughout this folder:

| Label | Meaning |
|---|---|
| **HDL-SIM** | simulated RTL (Verilator / Icarus), cycle counts only |
| **FORMAL** | property proved with SymbiYosys / Yosys (k-induction / BMC) |
| **SYNTH-EST** | Yosys synthesis cell counts or cell area; no placement, no wires, no timing sign-off |
| **ARCH-MODEL** | arithmetic or simulator projection from measured cycles plus stated assumptions |
| **PUB** | published price or specification, with a link |
| **PROPOSAL** | design decision on paper; not built |
| **PHYSICAL** | measured on a manufactured part. **Nothing in this folder has this label.** |

## 1. What exists (inventory)

| Area | Where | State | Evidence |
|---|---|---|---|
| VOID ISA (VZX v0/v1, tensor ISA) | `docs/ISA_SPEC.md`, `src/vz_rt.c`, `tools/voidc/` | software, CPU-executed, validated against `vz_llm` | `tests/test_vz*.py` |
| VOID LANG → voidc → VZX → VZX-H | `tools/voidc/`, `docs/VOID_ZERO_EXECUTION_ARCHITECTURE.md` | integrated end to end to the HDL engine (M4) | `tests/test_e2e_stack.py` |
| Compute engine `engine2` | `rtl/vz_engine2.sv` + QMV, VPU-SIMD, attention, MoE top-k, DMA units | HDL-SIM, full Qwen2.5-0.5B and OLMo-1B on one engine bit-exact vs device model | `tests/test_rtl_a5.py`, `docs/VOID_ZERO_HARDWARE_READINESS.md` |
| Quantized datapaths | `vz_qmv_unit`, `vz_q8_lane`, `vz_mx_lane` (MXFP4), BF16 path | HDL-SIM + FORMAL (lanes, MX lane) | `tests/test_rtl_qmv_mx.py`, `test_rtl_qmv_bf16.py` |
| Multi-engine mesh | `vz_mesh_vc`, `vz_mesh_router_vc`, `vz_engine2_node`, `vz_multi_engine2` | HDL-SIM 2×2 (3 engines); deadlock freedom FORMAL / CDG tool | `tests/test_rtl_multi_engine*.py`, `rtl/formal/fv_mesh_vc*.ys` |
| Host bridge | `vz_mesh_host_axil` (AXI4-Lite → mesh) | HDL-SIM + FORMAL; written for "PCIe DMA IP or an embedded CPU" | `tests/test_rtl_mesh_host_axil.py` |
| Reliability | `vz_ecc_secded`, `vz_mem_ecc` (scrubbing), `vz_mbist`, `vz_sram_wrap` | HDL-SIM, ECC FORMAL | `tests/test_rtl_ecc.py`, `test_rtl_mem_ecc.py`, `test_rtl_mbist.py` |
| Formal | 22 `.ys` scripts + run scripts in `rtl/formal/` | see `docs/REPORT_FORMAL_VERIFICATION.md` | — |
| RTL tests | 26 `tests/test_rtl_*.py` suites | pass at last full regression | `docs/VOID_ZERO_FINAL_REGRESSION.md` |
| FPGA flow | `fpga/` (Vivado / Quartus / Yosys templates, constraints, source lists) | templates; **never run on a board** | `docs/REPORT_FPGA_READINESS.md` |
| ASIC prep | `docs/REPORT_ASIC_READINESS.md` (SRAM inventory, reset / clock audit, UPF sketch) | paper; no PDK flow | — |
| Architecture simulator | `docs/VOID_MASSIVE_PARALLEL_ARCHITECTURE.md`, ARCH-SIM tools | 16–1600 logical units, hierarchical topology chosen | — |
| "VOID 1600" | logical workers time-multiplexed on physical engines | **not 1600 cores**; 1600 is a logical count | `docs/VOID_MASSIVE_PARALLEL_ARCHITECTURE.md` §2 |
| Memory Engine / Intelligence Engine | `docs/VOID_ZERO_MEMORY_ENGINE.md`, `docs/VOID_ZERO_INTELLIGENCE_ENGINE.md`, Python / C | software (budget, residency, streaming, scheduling) | platform tests |
| Platform (model import, orchestrator, projects, local cloud) | `tools/vz_model_import.py`, `vz_orchestrator.py`, `vz_projects.py`, `vz_platform.py` | software, CPU MEASURED | `results/platform/` |

## 2. What a physical processor needs vs what exists

| Needed in silicon | Exists? | Gap |
|---|---|---|
| AI compute (matrix-vector, quantized formats, vector ops, attention, MoE routing) | **yes**, `engine2` and units | timing closure, SRAM macros, power; the 3×3 mesh is not yet simulated |
| On-chip network | **yes**, VC mesh + routers, deadlock-free | sizes > 2×2 in simulation; physical link timing |
| Host interface into the mesh | **yes**, AXI4-Lite bridge | its 64 / 16-entry queues are flip-flops (SRAM in silicon) |
| A CPU on the chip | **no** (all drivers were testbenches or the host PC) | **built this phase**: `vz_rv32_core` control CPU (§3); application CPU still missing |
| Boot path (ROM, flash, image check) | **no** | **built this phase** (ROM, flash port, checksum); secure boot still missing |
| Interrupt controller | **no** (bridge had an irq line only) | **built this phase**: `vz_irq_ctrl` |
| Power / clock / thermal control | **no** (UPF sketch only) | **built this phase**: `vz_sysctl` + clock gate + reset sync; sensor and PLL are hard IP |
| ECC on CPU memory | unit existed (`vz_mem_ecc`) | **integrated this phase** (SRAM of the SoC) |
| DRAM controller + PHY | **no** | licensed IP (LPDDR5X); not buildable as open RTL with confidence |
| PCIe / NVMe interface | **no** | licensed PHY + controller IP |
| Security engine | **no** | design only (`PROCESSOR_MASTER_ARCHITECTURE.md` §6) |
| Package, socket, board | **no** | designed on paper this phase (`PHYSICAL_PACKAGE_DESIGN.md`, `MOTHERBOARD_ARCHITECTURE.md`) |
| PDK flow, P&R, STA, DFT | **no** | first step: an open PDK flow (sky130 cell mapping was done this phase, SYNTH-EST only) |

## 3. What this phase added (all HDL-SIM, nothing physical)

* `rtl/vz_rv32_core.sv`: an RV32I + machine-mode Zicsr control CPU written for this project. It was checked in lock
  step against an independent Python ISA model on 9,398 retired instructions and traps, including 149 interrupts.
  It also runs a clang-compiled C program. Three injected bugs were each caught.
* `rtl/vz_soc_small.sv`: reset synchroniser, clock gate model, interrupt controller, system / power / thermal
  controller, and an AXI4-Lite master that respects the gated cluster clock.
* `rtl/vz_soc_top.sv`: the SoC. The CPU, boot ROM, ECC SRAM (existing `vz_mem_ecc`), flash port, interrupt and
  system controllers, debug port, and the **existing** bridge plus the 3-engine mesh.
* `fw/`: C firmware compiled by clang for rv32i. It boots, checks the job image, powers the cluster up, drives the
  engines through the bridge, and handles interrupts and faults.
* `tests/test_hw_core.py` and `tests/test_hw_soc.py`: the firmware ran the tensor-parallel QMV + gather + SiLU job
  bit-exact against the device model. Thermal throttling and the critical trip, ECC single- and double-bit faults,
  and a corrupted boot image were also tested.

## 4. Rules kept
* No file in `rtl/`, `src/`, `tools/` or `tests/` (other than the two new test files) was modified.
* No 1600-core claim: 1600 / 10,000 / 100,000 are **logical** worker counts. Physical engines are counted separately
  (`AI_PROCESSING_ENGINE.md` §4).
* No frequency, power or performance claim for silicon. Prices carry a link or are marked as an estimate needing
  a quote.
