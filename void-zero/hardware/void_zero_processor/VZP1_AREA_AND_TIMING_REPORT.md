# VZP-1 area and timing report (IHP SG13G2)

Every number here is an **estimate from open tools**, labelled as one of:

- **SYNTH-EST**: Yosys 0.33 + IHP `sg13g2_stdcell` typ 1.20 V 25 °C.
- **P&R-EST**: OpenROAD 2.0-12381 placement / clock tree, with parasitics estimated from placement.

Nothing here is sign-off. There is no routed-and-extracted (SPEF) timing, no IO ring and no foundry DRC / LVS.
**No frequency is claimed except as "the STA of this database says".**

Reproduce:

```
tools/synth_vzp1.sh <sg13g2_stdcell_typ_1p20V_25C.lib> <out>                      # 40 min, 7 GB
PHYS=physical PLAT=<IHP lef/lib/tcl dir> NETLIST=<out>/vzp1_top.v OUT=<pnr> DIE_UM=2800 STAGE=cts \
    openroad -exit physical/vzp1_pnr.tcl                                                # 25 min
PLAT=.. PHYS=physical ODB=<pnr>/cts.odb OUT=<pnr> TAG=cts_typ PROP=1 PAR=placement LIB=typ \
    openroad -exit physical/vzp1_sta.tcl                                                # LIB=slow: slow corner
```

The PDK files come from IHP-Open-PDK (Apache-2.0) and the ORFS IHP platform scripts (BSD-3). They are downloaded
outside the repository, and nothing is copied in.

## 1. Synthesis (SYNTH-EST)

| Item | Value |
|---|---|
| Standard cells | 229,634 cells, **3.192 mm²** |
| Flip-flops | 21,691 `sg13g2_dfrbpq_1`: 1.063 mm² (33 % of the cell area) |
| Tie cells | 16,093 `tiehi`: flip-flops without reset map onto the reset flip-flop with `RESET_B` tied high, because the library has no plain DFF in the mapped set |
| SRAM macros | 1 × `RM_IHPSG13_1P_1024x64` (RAM 4 KiB + ECC); 1 × `256x64` (QMV results); 20 × `64x64` (program memory 2, activations 8, codes 8, epilogue meta 2) |
| Macro area (LEF) | 1024x64: 784.5 × 336.5 µm = 0.264 mm². 256x64: 784.5 × 118.8 = 0.093 mm². 64x64: 784.5 × 64.4 = 0.0505 mm² × 20 = 1.010 mm². **Total 1.368 mm²** |
| Logic + macros | **4.56 mm²** before placement buffering |

The engine's VPU banks stay as flip-flops (decision C in the RTL completion report). They are a large part of the
flip-flop area.

## 2. Floorplan and placement (P&R-EST)

**Core.**

- Die 2800 × 2800 µm. Core margin 17.5 µm, so the core is 2765 × 2765 µm = 7.645 mm².
- **This is core-only.** The 141 signal pins are placed on the core edge on Metal2 / Metal3 and include the
  simulation-only observation ports (`rvfi_*`, `con_*`, `dbg_*`).

**Macros.**

Placement is deterministic (`physical/vzp1_pnr.tcl`); this OpenROAD build has no `rtl_macro_placer`. Every IHP RM
macro has all 344 signal pins on its bottom edge (Metal2). Two floorplans were run:

| Attempt | Macro layout | Result |
|---|---|---|
| 1 | Three columns in the lower 36 % of the core, 40 µm gaps | Global-routing overflow 153,965, all in the macro area |
| 2 (current script) | Rows of three, orientation R0, a 150 µm channel below each row for the pin escape | Overflow 109,285, spread over the cell area (section 5) |

**Power grid and placement.**

- Tap cells, `cut_rows`, and the ORFS IHP power grid (`pdn.tcl`).
- Timing-driven global placement at 65 % density, `repair_design`, detailed placement: legal (`check_placement`).
- Placement buffering: 31,700 buffers inserted on 13,365 nets, 41,197 cells resized (20 ns run; the 30 ns run is
  similar).

**Design area after clock tree.** **5.25 mm², 69 % of the core** (cells + macros + buffers; attempt 2; 5.21 mm² in attempt 1).

**Pad-ring plan (not built).**

- IHP `sg13g2_io` pads are 80 × 180 µm; corners are 180 × 180 µm.
- A ring around a 2800 µm core would give a die of about 3.2 × 3.2 mm ≈ 10.2 mm², inside the 10–11 mm² target.
- **But the 2800 µm core does not route** (section 5). A routable core needs a lower utilisation, so the die grows
  beyond the target unless the logic shrinks (section 6).
- Signal pads: 22 link, 5 JTAG, 2 clocks, reset, 2 UART, external IRQ, 4 status LEDs = 37.
- Plus core / IO power pairs.
- That is about 60 pads, about 15 per side, which fits the 2800 µm side at an 80 µm pitch.

## 3. Timing (P&R-EST, after CTS, propagated clocks, placement parasitics)

**Constraints** (`physical/vzp1.sdc`):

- `clk` 30 ns, `lk_clk` 20 ns, `tck` 100 ns; asynchronous groups.
- Uncertainty 0.5 ns setup / 0.1 ns hold.
- QMV divider multicycle: 5 cycles setup, 4 hold.

| Floorplan, corner | WNS setup | TNS setup | Worst hold | Worst endpoints (setup) |
|---|---|---|---|---|
| Attempt 2, typ 1.20 V 25 °C | **−2.13 ns** | −161.1 ns | +0.01 ns | quantiser `isum` −1.29 ns, epilogue `t_r` −1.10 ns, result SRAM data inputs |
| Attempt 2, slow 1.08 V 125 °C (standard cells slow; **SRAM macros still typ**: no slow macro library downloaded) | **−20.65 ns** | −14,703 ns | +0.16 ns | `isum`, `t_r`, `inv`, `QB` |
| Attempt 1, typ | −2.90 ns | −162.7 ns | +0.01 ns | result SRAM data inputs −2.90 ns, `t_r` −0.45 ns |
| Attempt 1, slow | −21.84 ns | −13,054 ns | +0.16 ns | as above |

After global routing (attempt 2, typ), the STA with global-route parasitics gives WNS −14.73 ns. That route is
congested and full of detours (section 5), so this number describes an unroutable layout, not the design.

**What the STA says.**

- **Typical (after CTS, before routing):** the core clock would close at about **32–33 ns (≈30 MHz)**.
- **Slow corner:** about **51 ns (≈20 MHz)**, with typ macros.
- `lk_clk` (link, 20 ns) and `tck` (JTAG, 100 ns) meet in both corners: link worst setup slack +12.7 ns typ, +12.2 ns slow; JTAG +18.7 ns typ.
- These are estimates before routing, on a floorplan that does not route. They are **not** a timing result for silicon.

**Critical paths.** They are all in the engine; the CPU, link and JTAG have slack.

1. **QMV epilogue → result SRAM:** `obuf[0].u_epi.acc` → fp32 epilogue (≈270 cells) → `u_res` (256x64) `A_DIN`.
   This is the combinational on-chip fp32 epilogue (`vz_tile` EPI = 1). It is the worst path at typ: 32.7 ns.
2. **Epilogue `t_r`:** the same logic into the epilogue result register.
3. **QMV quantiser dividers** (`mx → inv`): fixed by DIVW = 4. They were **−91.8 ns at 20 ns** before the fix. Now
   they only show at the slow corner (−15.3 ns on a 5 × 30 ns budget).
4. **Quantiser multiply / round → `isum`, `QB`**, and the VPU `R` register: slow corner only.

**Fixes (not applied; each is RTL work, then verification, then another synthesis + P&R of about 1.5 h).**

- **Paths 1–2.** `vz_tile` EPI = 2 is the pipelined epilogue (H1.1, `rtl/vz_epi_pipe.sv`, bit-identical to EPI = 1,
  tested in the tile suites). It is **not usable for VZP-1 as is**: the SRAM memory option needs EPI = 1
  (`vz_tile` MEM != 0), and `vz_qmv_unit` hard-codes EPI = 1. Making the pipelined epilogue work with the SRAM
  memories is open RTL work.
- **Path 4.** A 2-stage quantiser multiplier (new RTL).
- **Without RTL changes.** Run the core clock at about 33 ns (typ) as the STA shows.

## 4. Power (P&R-EST, OpenSTA vectorless default activity; not a measurement)

| Corner | Total | Sequential | Combinational | Clock | Leakage |
|---|---|---|---|---|---|
| typ, 30 ns, attempt 2 | **70.8 mW** | | | | 0.06 mW |
| slow, 30 ns, attempt 2 | 56.2 mW | | | | 0.24 mW |
| typ, 30 ns, attempt 1 | 69.0 mW | 39.7 mW | 15.9 mW | 13.5 mW | 0.05 mW |
| slow, 30 ns, attempt 1 | 54.8 mW | 31.7 mW | 12.5 mW | 10.5 mW | 0.23 mW |

**The SRAM macros show 0 W.** The downloaded macro libraries carry no power tables, so the real total is higher.
There is no switching-activity (VCD / SAIF) annotation.

## 5. Routing

FastRoute ran with `-allow_congestion`, signal layers Metal2–Metal5 (ORFS IHP setting; TopMetal1 / 2 carry power).

| Attempt | Run time | Overflowing gcells | Total overflow (H / V) | Where |
|---|---|---|---|---|
| 1 (columns, 40 µm) | 61 min | 29,260 | 153,965 (53,107 / 100,858) | all in the macro area, y < 2000 µm |
| 2 (rows, 150 µm channels) | 88 min | 18,721 | 109,285 (19,585 / 89,700) | spread over the whole cell area, y 400–2400 µm |
| 3 (same rows, **3.4 mm die**, about 47 % utilisation) | 125 min | 15,888 | 57,108 (9,841 / 47,267) | **only inside the macro block** (x < 2800, y 400–2000 µm); the rest of the core is clean |

**Verdict.** **Not routable in any of the three runs.** Detailed routing (TritonRoute) was therefore **not
started**, and **there is no DRC count**, because there is no routed layout.

**Diagnosis from run 3.** The lower utilisation removed the overflow everywhere except the macro block.

- The 7 macro rows span the core width with only 60 µm gaps between the macros.
- The macros block the lower metals.
- So vertical wires can cross the block only through those gaps and the margins, and vertical overflow dominates.

**Next floorplan (not run).**

- Put the macros on the core periphery (left / right edges, rotated so that the pin edge faces the core), or
  leave wide vertical channels (≥ 200 µm) through the block.
- Then repeat the run: about 3 h here, on the 2.8 mm die first.

After routing (run 3, typ), the STA with global-route parasitics gives WNS −10.95 ns. That route is still congested.

## 6. Exact blockers to sign-off

0. **Routability / area.**
   - The placed design does not route in a 2.8 mm core or a 3.4 mm core with the current macro rows (section 5).
   - The 3.4 mm run shows that the macro arrangement is the main blocker. A periphery macro floorplan is the next
     step.
   - If the periphery floorplan still needs a lower utilisation, the core grows to about 3.3–3.6 mm (40–50 %
     utilisation). With the pad ring that is a die of about 3.7–4.0 mm, **≈14–16 mm² (ARCH estimate)**, above the
     10–11 mm² target. Whether the 2.8 mm core routes with a better floorplan is **not known yet**.
   - To stay on target, the logic must shrink. The candidates:
     - the VPU banks: 2 × 128 × 32 flip-flops, kept for same-cycle read + write;
     - the simulation-only ports and their logic;
     - the 16,093 tie cells (flip-flops without reset);
     - narrower QMV data paths (256-bit weight beat).
   - Alternatively, the owner accepts a larger die.
1. **No IO ring.** The `sg13g2_io` LEF is available, but pad placement, ESD and bond plan are not done.
2. **No sign-off DRC / LVS.** KLayout and the IHP DRC / LVS decks are not installed. Only the OpenROAD router's own
   DRC exists.
3. **No extracted (SPEF) STA after detailed routing,** no slow-corner SRAM libraries, and no OCV / derating.
4. **Timing does not close at the 30 ns target** (typ WNS −2.13 ns after CTS). The fixes are listed in section 3.
5. **Simulation-only observation ports** (`rvfi_*`, `con_*`, `dbg_*`) are still top-level pins. For tape-out they
   must be removed or tied internally. This also removes their logic.
6. **No scan chains or ATPG.**
7. **No IR-drop / EM analysis, no fill, no seal ring.**
