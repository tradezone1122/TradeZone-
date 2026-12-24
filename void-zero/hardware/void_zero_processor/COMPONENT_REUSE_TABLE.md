# VOID ZERO PROCESSOR — Reuse of existing project components

| Existing component | Path | Reuse in the processor | Change needed | Used in VZP-0 SoC (HDL-SIM)? |
|---|---|---|---|---|
| compute engine `engine2` + QMV / VPU / attention / MoE / DMA units | `rtl/vz_engine2.sv`, `rtl/vz_qmv_unit.sv`, … | **direct**: the AI processing engine | SRAM macros instead of behavioural arrays; timing closure | **yes** (3 engines) |
| VC mesh + routers + node agent | `rtl/vz_mesh_vc.sv`, `vz_mesh_router_vc.sv`, `vz_engine2_node.sv` | **direct**: on-chip interconnect | 3×3 configuration in simulation | **yes** (2×2) |
| multi-engine top | `rtl/vz_multi_engine2.sv` | **direct**: compute cluster | none | **yes** |
| AXI4-Lite host bridge | `rtl/vz_mesh_host_axil.sv` | **direct**: CPU → mesh | queues to SRAM in silicon | **yes** |
| SECDED ECC memory with scrubbing | `rtl/vz_mem_ecc.sv`, `vz_ecc_secded.sv` | **direct**: CPU SRAM (and engine memories later) | none | **yes** |
| SRAM wrapper + MBIST | `rtl/vz_sram_wrap.sv`, `vz_mbist.sv` | direct for DFT | bind to PDK macros | not yet |
| task pull (work stealing) | `rtl/vz_task_pull.sv` | building block of the hardware Intelligence Controller | integrate with a task queue | not yet |
| AXI memory model (testbench) | `rtl/tb/axi_mem_file.sv` | testbench reuse | none | **yes** (SoC testbench) |
| formal scripts | `rtl/formal/` | method and properties reused for new blocks | add new properties | — |
| FPGA flow templates | `fpga/` | step 2 (FPGA prototype) | add the SoC top + CPU | not yet |
| VOID ISA / VZX, voidc, VZX-H | `docs/ISA_SPEC.md`, `tools/voidc/`, `tools/vz_a5.py` | software contract unchanged | none | **yes** (job image = VZX-H programs + flits) |
| host script format | `tools/vz_multi.py` (Host) | the boot-flash job image is this script | none | **yes** |
| Memory Engine / Intelligence Engine | `docs/VOID_ZERO_MEMORY_ENGINE.md`, `docs/VOID_ZERO_INTELLIGENCE_ENGINE.md` | runs on the application CPU (VZP-2); its budget planner sizes DRAM / SSD use | port to the board's Linux | software only |
| platform (import, orchestrator, projects, local cloud) | `tools/vz_model_import.py`, `vz_orchestrator.py`, `vz_projects.py`, `vz_platform.py` | runs on the application CPU; offloads compute to the engines | an engine backend for the orchestrator | software only |
| ARCH-SIM (parallel architecture) | `docs/VOID_MASSIVE_PARALLEL_ARCHITECTURE.md` | chooses topology / unit counts | calibrate with FPGA data | — |
| **new this phase** | `hardware/void_zero_processor/rtl/` | control CPU, interrupt / system controllers, SoC top | — | **yes** |
