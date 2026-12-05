# VOID ZERO — ASIC Readiness Report

**Status in one line:** the RTL is written for ASIC-friendly structure (one clock, no latches, synchronous SRAM-shaped
memories, no gated clocks), but **no ASIC step has been run**. There is no ASIC library, SRAM compiler, DFT tool, UPF
tool or STA tool on this machine, so every ASIC item below is **BLOCKED** or **NOT IMPLEMENTED**, with the reason.
Nothing here is a timing, area or power claim for silicon.

Labels: **CHECKED** = verified here with a tool · **BY INSPECTION** = read from the RTL, no tool · **BLOCKED** = needs a
tool or library not available · **NOT IMPLEMENTED** = design work not done.

## 1. Clocks and CDC

| Item | Status | Evidence |
|---|---|---|
| Clock domains inside the design | one (`clk`; `aclk` in `rtl/vz_axi_tile.sv` is the same single domain) | BY INSPECTION: every module has exactly one clock input |
| Gated clocks / generated clocks | none | BY INSPECTION |
| CDC inside the design | none needed | follows from one domain |
| CDC at the chip boundary (host link, DDR/HBM controller, PCIe) | **NOT IMPLEMENTED** | those controllers run on their own clocks; async FIFOs (gray-code pointers, 2-flop synchronisers) are needed at each AXI boundary |
| CDC lint (e.g. Spyglass CDC, Questa CDC) | **BLOCKED** | no CDC tool here |

## 2. Reset

| Item | Status |
|---|---|
| Style | 20 of 27 RTL files: asynchronous assert (`negedge rst_n`); the other 7 are datapath / wrapper modules without reset on the data path (validity tracked by the caller) — BY INSPECTION |
| Reset synchroniser (async assert, sync de-assert) | **NOT IMPLEMENTED** — required at the top level |
| Reset-domain-crossing check | **BLOCKED** (no tool) |

## 3. Memories (SRAM)

All memories are behavioural arrays with a **registered (1-cycle) read**, the access shape of a single-port or
1R1W synchronous SRAM. Mapping them to macros is a wrapper per memory — **NOT IMPLEMENTED**; no SRAM compiler
(**BLOCKED**).

| Memory | Module | Shape (default parameters) | Macro candidate |
|---|---|---|---|
| Data memory banks | `vz_vpu_simd` | L = 16 banks × 2^AW / L words × 32 bit (AW = 18: 16 × 16 K × 32) | 16 × 1R1W 16K×32 |
| Instruction memory | `vz_engine2` | 2^IAW = 512 × 128 bit | 1 × 512×128 |
| Weight banks | `vz_tile` | LANES = 16 × 2^BANK_AW = 4096 × 256 bit | 16 × 4K×256 |
| Activation buffer | `vz_tile` | 2^ACT_AW × 512 bit (+ 64-bit meta) | register file or small SRAM |
| Result buffers | `vz_tile` | LANES × 2^OUT_AW × 32 bit | small SRAM |
| Quantiser buffers | `vz_qmv_unit` | 64 × 32, 64 × 8 | flip-flops |
| NoC FIFOs | `vz_mesh_router(_vc)` | 5 (× V) × 4 × 64 bit | flip-flops |

Still to do for ASIC memories: macro wrappers, MBIST (**NOT IMPLEMENTED**), redundancy / repair (**NOT IMPLEMENTED**).
The FPGA estimate maps these to BRAM / LUTRAM (see `results/a_items/synth_summary.json`); that is not an ASIC area figure.

## 4. DFT

| Item | Status |
|---|---|
| Latches | none — CHECKED: no latch cells in any Yosys synthesis report (`results/a_items/hdl`, `results/h2_h9/hdl`) |
| Fully synchronous, single clock, no gated clocks | yes — BY INSPECTION (scan-friendly) |
| Scan insertion, ATPG, fault coverage | **BLOCKED** — needs DC/Genus + Tessent/TetraMAX (or similar) and a cell library |
| MBIST | **NOT IMPLEMENTED** (needs the SRAM macros first) |
| JTAG / boundary scan | **NOT IMPLEMENTED** |
| Test-mode muxing of the asynchronous resets | **NOT IMPLEMENTED** (required with async resets under scan) |

## 5. Power intent (UPF)

**NOT IMPLEMENTED; no UPF tool (BLOCKED).** Proposed starting point, written here as a plan, **not checked by any tool**:

```
# UNVERIFIED sketch — one always-on domain; candidate switchable domains for idle tiles / VPU later
create_power_domain PD_TOP -include_scope
create_supply_net VDD -domain PD_TOP
create_supply_net VSS -domain PD_TOP
set_domain_supply_net PD_TOP -primary_power_net VDD -primary_ground_net VSS
# later: create_power_domain PD_TILE<n> -elements {u_cluster/u_tile<n>} + isolation (clamp 0 on outputs) + retention
#        for the result buffers if a tile is switched off between layers
```

Power gating, isolation, retention and DVFS are design decisions that need a target library. Nothing is measured.

## 6. Timing

- **No STA has been run (BLOCKED: no ASIC library, no STA tool).** The FPGA flow is a Yosys resource estimate without
  place-and-route or timing either.
- Known long paths, BY INSPECTION: the combinational fp32 functions (`fp_add`, `fp_mul`, `fp_div` in
  `rtl/vz_fp32.svh` / `vz_fpdiv.svh`) used single-cycle in the VPU and the QMV quantiser. Pipelined forms exist for
  the adder (`vz_fadd_pipe`, 3 stages) and now the multiplier (`vz_fmul_pipe`, 3 stages, tested bit-identical:
  `tests/test_rtl_fmul.py`); they are **not yet wired into** `vz_vpu_simd` (NOT IMPLEMENTED). The divider has no
  pipelined form.

## 7. Verification state relevant to ASIC sign-off

| Item | Status |
|---|---|
| Functional HDL simulation of every unit and the A5 sequencer | CHECKED (HDL-SIM, Icarus and Verilator) — see REPORT_RTL_INTEGRATION.md |
| Formal (k-induction, Yosys SAT) | CHECKED for: mesh router, DMA, DMA-MO, Q4/Q8 lanes, engine2 sequencer, VPU control — see REPORT_FORMAL_VERIFICATION.md |
| Gate-level simulation | **BLOCKED** (no netlist from an ASIC flow) |
| Equivalence RTL ↔ netlist | **BLOCKED** |
| Physical design, DRC/LVS, signoff | **BLOCKED** |

## 7a. Changes of the Chief-Architect phase (2026-12-04)
- New register-heavy blocks an ASIC flow would have to size: the fused-sigmoid pipeline in `vz_moe` (`FSIG = 1`:
  42 stages, each holding a 16 × 32-bit register copy before synthesis prunes dead registers), the per-lane pipelined
  multipliers in `vz_vpu_simd` (`FP = 1`), the 512-bit beat buffers in `vz_qmv_unit` (`WDW = 512`). All default off.
- The CW = 2 / MW = 8 tile sub-banks split the code / meta memories into 2 / 8 banks: more, smaller SRAM macros
  (memory-compiler choice, **needs a PDK**, B7).
- Still single clock domain, synchronous active-low reset in the new logic; no new CDC.
- Nothing here is manufacturability evidence: no PDK, no memory compiler, no DFT insertion, no STA (B7).

## 8. What has to happen before tape-out (ordered)

1. Choose a process and get its cell library + SRAM compiler (not purchasable under this session's rules).
2. Pipeline the fp32 datapath of the VPU and quantiser; add reset synchronisers and boundary CDC FIFOs.
3. SRAM wrappers + MBIST; scan insertion and test-mode reset handling.
4. Synthesis with real constraints, STA, power analysis, UPF if domains are split.
5. Gate-level simulation of the A5 programs (the OLMoE layer program is the natural workload).

## 9. Pre-hardware phase: `asic/` folder, generic synthesis, SRAM macro list

* `asic/README.md` — the ASIC step table (what ran, what needs a PDK / SRAM compiler / tools).
* `asic/constraints/vz_engine2_axi.sdc.template` — timing-constraint template, every number open (`@@...@@`).
* **Generic ASIC-style synthesis (SYNTH-EST, Yosys 0.33 internal cell library, small engine parameters L 2, AW 10,
DMAX 16, IAW 6, QACT_AW 3, DDW 256, production-size QMV tile; `asic/scripts/synth_generic.ys`):**

| Build | Logic cells (generic) | Flip-flops | Memories kept as SRAM / ROM macros | Run |
|---|---|---|---|---|
| QMX 0 (no MXFP4) | 837,946 | 19,244 | 62 | 505 s, no latches |
| QMX 1 (MXFP4 QMV, Kimi) | 1,281,506 (+53 %) | 26,892 | 62 | 515 s, no latches |

Generic cells are not gates of any process: no area, timing or power follows from them. Memory list
(`results/a_items/asic_mem_list.json`, `asic/scripts/mem_list.py`; 62 memories, 19.06 Mbit): 16 × 4096×256 weight
banks, 16 × 4096×32 Q4 meta, 16 × 256×32 lane memories, 2 × 512×32 VPU data (2 read / 1 write port), 64×128
instruction memory, 8×512 activation buffer, 8×64 activation meta, and 9 small read-only microcode tables (ROM).
The first attempt mapped the memories to flip-flops (`memory_map`) and ended in `std::bad_alloc`; log kept.

* SRAM compiler step: each memory of the list becomes a macro of the chosen process (1R1W except the VPU data memory,
  2R1W, which may be split into two 1R1W copies); the read-only microcode tables become ROM or logic. MBIST per macro
  (DFT plan §4). Needs the SRAM compiler of the PDK — not available here.
