# VOID ZERO — FPGA deployment, host driver architecture and on-board verification plan (R phase)

**Status: nothing in this document has run on an FPGA.** No board, no vendor tool, no bitstream, no clock frequency, no
pinout, no memory part has been chosen or measured (blockers B1 / B2, decision D1 in `docs/FINAL_BLOCKERS.md`). Every
board-specific value is a `@@NAME@@` placeholder in `fpga/`. What *is* verified is labelled: HDL-SIM (Verilator),
FORMAL (Yosys SAT), SYNTH-EST (Yosys, no timing).

## 1. What goes on the board

| Configuration | RTL top | Host interface | Memory interfaces | Verified how |
|---|---|---|---|---|
| A. one engine (first target) | `rtl/vz_engine2_axi.sv` | AXI4-Lite slave (register map v3, `docs/H1_BOARD_REQUIREMENTS.md` §6) + level IRQ | AXI4 read master (weights, QWDW bits) + AXI4 read/write master (data DMA, DDW bits), 64-bit addresses via W_BASE / D_BASE | HDL-SIM through AXI-Lite only (`tests/test_fpga_board_engine2.py`); the engine's QMV / DMA AXI masters and sequencer are FORMAL-proven |
| B. several engines | `rtl/vz_mesh_host_axil.sv` + `rtl/vz_multi_engine2.sv` | AXI4-Lite slave of the bridge (TX / RX flit queues, IRQ) | per engine: the same two AXI4 masters (HBM pseudo-channels or a shared interconnect); the multi-engine top exposes 32-bit engine addresses, so the board top adds each engine's base (the 64-bit W_BASE / D_BASE registers exist only in the single-engine wrapper) | HDL-SIM through AXI-Lite only (`tests/test_rtl_mesh_host_axil.py`); node agent FORMAL; mesh router FORMAL (bounded wait) + STRUCTURAL CDG |

The board-specific top (not in this repository, it depends on the board) adds: clocking (PLL / MMCM) and a reset
synchroniser, the host-link IP (PCIe DMA IP or an embedded CPU) presenting AXI4-Lite to the wrapper / bridge, the memory
controller IP(s) and an AXI interconnect to the masters, and the interrupt routing (MSI / MSI-X through the PCIe IP).

## 2. Driver architecture (host side)

```
application (VOID LANG program, model file)
   │  voidc -> VZX -> tools/vz_vzx2h2.py -> VZX-H v2 program + data-memory image + external weight image
   ▼
VOID runtime backend VZ_BK_FPGA (src/, exists with a MOCK device; real device = this driver)
   │  load model / program, run position, read results, errors
   ▼
driver library (per configuration)            ── A: register access to vz_engine2_axi
   │                                            ── B: flit protocol through vz_mesh_host_axil (+ tensor-parallel
   │                                                  scheduler = tools/vz_tp.py logic)
   ▼
kernel / user-space MMIO (PCIe BAR mapping or UIO / VFIO) + DMA engine of the PCIe IP for bulk weight upload
```

### 2.1 Configuration A (one engine), procedure — the same sequence `rtl/tb/tb_engine2_axi.sv` runs in HDL-SIM
1. **Probe:** read ID (`0x565A0003`) and CAPS (L, AW, IAW, QACT_AW, QWDW, DDW, MFS, VFP, QOUTS). Refuse a program built
   for other parameters (the translator records them).
2. **Place images:** write the external weight image (and the optional DMA image) into board memory with the PCIe IP's
   DMA (not through the engine); write W_BASE / D_BASE with their board addresses.
3. **Data memory:** MEM_ADDR = 0, then MEM_DATA writes (auto-increment) of the non-zero words of the translator's image.
4. **Program:** IMEM_ADDR, then IMEM_D0..D3 per instruction (the D3 write commits). Several programs may stay resident;
   START_PC (0x070) selects which one runs.
5. **Run a position:** write the position data (token id, RoPE row, descriptors), START_PC, CTRL.START; wait for the
   interrupt (IRQ_EN bit 0) or poll STATUS.done.
6. **Check:** STATUS err_code / qmv_err / dma_err / nonfinite; any nonzero code stops the run and is reported with the PC.
7. **Read results:** MEM_ADDR + MEM_DATA reads (logits, or only the argmax region if the program computes it).
Host access while busy is refused by the wrapper (SLVERR, STATUS[15]) — the driver treats SLVERR as a bug.

### 2.2 Configuration B (multi-engine), procedure — the same loop `rtl/tb/tb_multi_engine2_axil.sv` runs in HDL-SIM
* **Send** a 128-bit request flit: TX_W0..TX_W2, then TX_W3 queues it. Before writing, TX_FREE > 0 (else drain RX and
  retry).
* **Response credits (mandatory):** RD, STAT, START, COPY and COPYM each produce exactly one response flit to the host.
  The driver keeps `outstanding <= RXD` (CAPS[23:16] = log2 RXD) by draining RX before sending another
  response-producing request. A COPY / COPYM addressed to the host itself (node 0) must not exceed the free RX space.
  Reason: the bridge never back-pressures VC 0 (the mesh deadlock-freedom argument requires it), so a flit that finds
  the RX queue full is **dropped and counted** (RX_DROPPED, STATUS[2], IRQ bit 2). The HDL-SIM test shows both sides:
  with credits nothing is dropped (192 responses through a 64-entry queue); without them the overflow is counted.
* **Receive:** RX_COUNT, then RX_W0..RX_W3 per flit (the RX_W3 read removes it).
* **Load:** WR2 flits (two words each) to every engine; programs by IWL / IWH at any base address; START carries the start
  instruction (resident programs).
* **Run:** the tensor-parallel schedule of `tools/vz_tp.py` (broadcast with COPYM, per-engine slice descriptors, START,
  wait DONE flits, gather with COPY, restore engine 0's descriptor). DONE flits carry the engine status; IRQ bit 1 fires
  on DONE.

### 2.3 Interrupts
* Engine wrapper: IRQ_EN [0] done, [1] error; IRQ_STAT W1C; level output.
* Bridge: IRQ_EN [0] RX not empty, [1] a DONE flit arrived, [2] RX overflow; IRQ_STAT W1C; level output.
* Both are level interrupts; the PCIe IP turns them into MSI / MSI-X. Verified in HDL-SIM: the DONE interrupt fires
  (`results/a_items/mesh_host_axil.json` irq_cycles > 0; `tests/test_fpga_board_engine2.py`).

## 3. Model-loading workflow and its cost (arithmetic, not measured on a board)
| Step | Qwen2.5-0.5B | OLMoE-1B-7B | OLMo-1B |
|---|---|---|---|
| external weight image (board memory, by PCIe DMA) | ≈ 0.3 GB | ≈ 4.3 GB (split: QMV port + DMA port) | ≈ 1.47 GB |
| data memory (engine SRAM, AXI-Lite or WR2 flits) | 2^19 words (2 MB) | 2^22 words (16 MB) | 2^20 words (4 MB) |
| program per position | 1,792 instructions | see `results/full_model/olmoe_1b_7b_engine.json` | see `results/full_model/olmo_1b_engine.json` |
Only the non-zero data-memory words are written (the translator image is sparse). The weight upload dominates and its
time depends on the PCIe link of the chosen board (unknown, B1 / D1).

## 4. Synthesis and place-and-route scripts
* `fpga/vivado/build_engine2.tcl.template` (synth → opt → place → route → reports → bitstream) and
  `fpga/constraints/vz_engine2_axi.xdc.template`: TEMPLATES, **never run**; every clock period, pin, I/O standard and
  memory-IP constraint is a placeholder that must come from the board's documents (B2).
* `fpga/sources_engine2.f` (configuration A), `fpga/sources_multi_engine2.f` (configuration B).
* `fpga/yosys/synth_engine2_small.ys`: the Yosys SYNTH-EST script (vendor-free; cell counts only, no timing). Result and
  status: `docs/REPORT_FPGA_READINESS.md` §7.

## 5. On-board verification plan (to run when B1 / B2 are resolved)
1. Register smoke test: ID / CAPS / scratch registers; SLVERR on access while busy.
2. Data / program memory round trip through AXI-Lite (and WR2 through the bridge).
3. The HDL-SIM unit programs (`tests/test_rtl_a5.py`, `tests/test_rtl_multi_engine*.py`) replayed through the driver:
   results must be identical bit for bit to the HDL-SIM / device-model results stored in `results/`.
4. Whole models: Qwen2.5-0.5B, OLMoE-1B-7B, OLMo-1B — every position's data memory compared bit for bit with the
   device model (`tools/vz_a5.py seq2_exec`), tokens with the CPU runtime; then cycle counters (CYCLES, QMV_CYC, …)
   compared with the HDL-SIM counts at the same AXI latency.
5. Only after 1-4: timing (WNS ≥ 0 at a stated clock from the vendor report), throughput (tokens / s at that clock),
   power (needs B5). None of these numbers exists today.
