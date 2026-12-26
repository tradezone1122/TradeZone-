# VZP-1: proposed epilogue pipeline stage (for owner approval; NOT implemented)

Status: proposal only. No RTL file has been changed. The labels follow the project rules: P&R-EST = OpenROAD estimate on
a placed / globally routed database; ARCH = derived from the RTL by reading it.

## 1. The failing path (P&R-EST)

Source: attempt 6 database (`grt.odb`, sides floorplan, 3.0 mm core), OpenSTA, `report_checks -path_group clk`,
typical corner 1.20 V / 25 C, 30 ns core clock (`physical/vzp1.sdc`).

| Item | Value |
|---|---|
| WNS, clk group, placement parasitics | -2.00 ns (TNS -103.09 ns) |
| WNS, clk group, global-route parasitics after repair (attempt 6 report) | -3.70 ns (TNS -242.42 ns, 96 endpoints) |
| Violating endpoints (placement parasitics, first 300 listed) | 62, all `u_eng.eng.qmv.tile.genblk6.g_epi.g_wm_sram.u_res.bk[0].col[0].m256.u/A_DIN[*]` |
| Worst path | flip-flop `_409895_` -> `u_res` `A_DIN`, data arrival 33.855 ns, 287 pins (about 240 cells) |
| Cell mix | o21ai, a21oi, nand2b, nor2b, or2 (carry / normalisation logic of fp32 adders), plus buf_8 / buf_16 |

Other clock groups meet timing: the link clock has +18.4 ns of slack.

## 2. Cause (ARCH, from the RTL)

VZP-1 builds the QMV tile with `EPI = 1, MEM = 1` (`rtl/vz_tile.sv`, `g_epi` / `g_wm_sram`). In `rtl/vz_epi_lane.sv`:

```
assign acc_n = first ? t_r : fp_add(acc, t_r);   // fp32 adder 1
assign off_n = ...         fp_add(off, q_r);     // fp32 adder 1' (parallel)
assign y     = fp_add(acc_n, off_n);             // fp32 adder 2, in series
```

`y` of every lane goes straight to `.din(y_all)` of the result SRAM `u_res`, with no register:
flip-flop -> fp32 add -> fp32 add -> SRAM setup in one 30 ns cycle. This one structure produces every violating
endpoint. Moving the macro cannot fix it: the delay is in the logic, not in the wires.

## 3. Proposed change (option B, recommended)

Write the result one cycle later. Compute it from the accumulator registers, which already hold `acc_n` / `off_n`
after the last group of the row:

1. `vz_epi_lane.sv`: add an output `y_reg = fp_add(acc, off)`. This is the same addition, taken from the registered
   `acc` / `off` and not from `acc_n` / `off_n`. Keep the old `y` port so `EPI = 1` with `MEM = 0` stays unchanged.
2. `vz_tile.sv`, branch `g_wm_sram` only:
   - delay `r_we`, `e1_rb` and `e1_mask` by one register stage;
   - drive `u_res.din` from the `y_reg` of all lanes.
3. Delay the completion `cpl` by the same one cycle in the `MEM != 0` case. This keeps `done` after the SRAM write, so
   a host read can never see a stale word.
4. Hazard check: the next row's first group overwrites `acc` / `off` at the end of the cycle in which the delayed
   write reads them, so the read sees the old value. The address mux (`r_we ? rb : rd_addr`) uses the delayed `r_we`.

The new path is flip-flop -> one fp32 adder -> SRAM `din`. That is about half of today's logic.

| Item | Option B (recommended) | Option A (register `y` before the SRAM) |
|---|---|---|
| Logic in front of the SRAM | 1 fp32 adder | none; the 2-adder path now ends at a flip-flop |
| Extra flip-flops (VZP-1: 2 lanes, OUT_AW = 8) | about 12 (we 1 + row 8 + mask 2 + cpl 1) | about 76 (64 data + 12) |
| Expected slack, ESTIMATE | positive, several ns | likely still negative: only the SRAM setup time is removed |
| Latency | +1 cycle per QMV command (no throughput change) | +1 cycle per command |
| Results | bit-identical: same additions in the same order | bit-identical |

The slack figures are ESTIMATES from halving the 240-cell path. They are not measured; they must be measured by a new
synthesis plus P&R run.

## 4. Verification needed after approval

1. The existing QMV / epilogue HDL tests against `tools/vz_hdl.py` `epilogue_ref`, with expected values unchanged:
   - `EPI = 1, MEM = 1` (the VZP-1 configuration);
   - `EPI = 1, MEM = 0` (unchanged branch);
   - `EPI = 2`.
2. VZP-1 end-to-end firmware test, then the full regression.
3. The QMV unit formal proof (Q3), re-run, because the completion timing changes by one cycle.
4. Re-synthesis (QDIVW = 4), then STA on the new netlist. Report WNS / TNS as SYNTH-EST, then P&R-EST.

## 5. What does not change

No compute unit, SRAM macro, memory capacity or function is removed. The VZM / VZX / VZX-H formats, the ISA, the
register map and the results all stay the same. The only visible effect is one extra cycle of QMV completion latency.
