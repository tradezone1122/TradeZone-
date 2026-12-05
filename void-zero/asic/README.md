# VOID ZERO — ASIC preparation (no ASIC step has been run; no PDK, SRAM compiler or sign-off tool is available here)

| Step | State | Needs |
|---|---|---|
| 1. RTL elaborates and maps to generic logic, no latches | `asic/scripts/synth_generic.ys` (Yosys internal cells, SMALL parameters; QMX 0: 837,946 cells, QMX 1: 1,281,506; memories kept as macros) — SYNTH-EST | — |
| 2. Timing constraints | `asic/constraints/vz_engine2_axi.sdc.template` — template, every number open | the target clock from the SoC, the cell library |
| 3. Memories -> SRAM macros (+ MBIST) | macro list extracted (`asic/scripts/mem_list.py` → results/a_items/asic_mem_list.json: 62 memories, 19.06 Mbit at small parameters); macros NOT generated | **SRAM compiler of the chosen process** |
| 4. Technology synthesis + STA | NOT RUN | **PDK (cell .lib / LEF)**, a synthesis tool (Genus / DC, or OpenROAD flow for an open PDK) |
| 5. DFT (scan, MBIST, JTAG) | plan only (docs/REPORT_ASIC_READINESS.md §4) | DFT tool, the macros of step 3 |
| 6. Power estimation | NOT RUN; switching activity can be produced now from the Verilator runs (VCD/SAIF) for later use | the .lib power data (PDK) |
| 7. Floorplan, P&R, sign-off (DRC/LVS/IR/EM) | NOT RUN | PDK + P&R tool |
| 8. Tape-out | NOT RUN — nothing in this repository is manufacturability evidence | all of the above |
