# VZP-1 physical design, phase 2: macro floorplans, routing layers, detailed routing

Status words: **P&R-EST** (OpenROAD estimate, not sign-off). Nothing in this file is a silicon-readiness claim.
Runs 1-3 (phase 1) are kept unchanged in `results/vzp1_pnr/attempt*` and `physical/vzp1_pnr.tcl`. Phase 2 uses
`physical/vzp1_pnr2.tcl` (new file) and `physical/vzp1_route_summary.py`. Results: `results/vzp1_pnr/screen_*`,
`results/vzp1_pnr/attempt4_*`, and the `phase2_*` keys of `results/vzp1_pnr/summary.json`.

Architecture unchanged in every run: the same netlist (`synth_vzp1.sh`, QDIVW=4): 229,634 cells, 22 SRAM macros
(1 x 1024x64 RAM, 1 x 256x64, 20 x 64x64), 1,367,619 um2 of macro area, the full engine (L=2, QLANES=2, QMEM, IMEM),
CPU, link, JTAG, DFT. No unit, port or SRAM bit was removed to make routing pass.

## 1. Defects in phase 1 found and fixed

| Defect | Effect in runs 1-3 | Fix in phase 2 |
|---|---|---|
| The IHP platform `pdn.tcl` defines only the standard-cell grid. The SRAM power pins (`VDD!`, `VDDARRAY!`, `VSS!`, Metal4) had no global connection and no grid. | All 22 macros unpowered in runs 1-3: their layouts were not electrically valid, whatever the routing result. | `add_global_connection` for the three pins, plus two macro grids: unrotated macros: Metal5 straps (2 um / 20 um) connected Metal4-Metal5-TopMetal1; rotated macros: TopMetal1 straps connected Metal4-TopMetal1-TopMetal2. `check_power_grid`: "All PDN stripes on net VDD are connected", same for VSS (PSM-0040), every run. |
| An empty net `zero_` (no terminals) is typed GROUND by the netlist reader. | TritonRoute stops: DRT-0305 (seen in attempt 4, first try). | Before `detailed_route`, POWER / GROUND nets that are not special and have no terminals are re-typed SIGNAL. Nothing removed. |
| No timing / hold repair after global routing. | 203 hold violations (worst -0.31 ns) on global-route parasitics (attempt 4 first try). | Incremental repair after global routing (`global_route -start_incremental`, `repair_design`, `repair_timing -setup`, `repair_timing -hold`, `-end_incremental`), as in the ORFS flow. Hold: 0 violations after it. |

## 2. Floorplans: SRAM macros on the core boundary, pin edge toward the logic

Every IHP RM macro has all its ~344 signal pins on one long edge (the bottom edge in R0, Metal2) and blocks Metal1-Metal4
over its whole area (OBS); Metal5 and the two top metals can cross it. Runs 1-3 put the macros in rows inside the core,
which left only 60 um gaps for vertical wires across a 2,400 um wide macro block.

Phase 2 places the macros in lanes parallel to the core edges. The orientation is chosen per macro by placing it in each
of the 8 orientations and measuring where its `A_DIN[0]` pin lands, so the pin edge always faces the core
(left edge: R90, right edge: R270, bottom edge: MX, top edge: R0; recorded per macro in each `flow_summary.txt`).
Between lanes and in front of each pin edge there is a 120 um channel (`CH`), a 10 um placement halo around every macro
(`cut_rows -halo_width_x/y`), and 40 um between macros in a lane.

| Floorplan (`FP`) | Description |
|---|---|
| `rows` | Runs 1-3 (reference): rows of 3, R0, channel below each row. |
| `sides` | 11 macros in lanes along the left edge, 11 along the right edge; the centre of the core is free for logic. |
| `ring` | Lanes along all four edges (5 bottom, 6 left, 6 right, 5 top). |

## 3. Routing layers: are four signal layers enough?

IHP SG13G2 has 7 metals: Metal1-Metal5 (pitch 0.48/0.42 um), TopMetal1 (vertical, pitch 3.28 um, width 1.64 um) and
TopMetal2 (horizontal, pitch 4.0 um, width 2.0 um). The tech LEF declares all seven as ROUTING layers. The ORFS IHP
platform routes signals on Metal2-Metal5 only (`MIN/MAX_ROUTING_LAYER`) and uses TopMetal1/2 for the power grid.

Global-routing resources measured by FastRoute (GRT-0053, derated, 3.0 mm core):

| Layer | Dir | Metal2-Metal5 run | Metal2-TopMetal1 run |
|---|---|---:|---:|
| Metal2 | V | 2,349,284 | 2,349,284 |
| Metal3 | H | 2,752,642 | 2,752,642 |
| Metal4 | V | 2,351,642 | 2,351,642 |
| Metal5 | H | 2,820,308 | 2,033,764 |
| TopMetal1 | V | - | 135,946 (41 % taken by the PDN stripes) |

Answer: with the macros inside the core (runs 1-3), four layers were not enough at any core size tried (overflow 57k-154k).
With the macros on the periphery, four layers come close (overflow 817 at 3.0 mm, 1,909 at 2.8 mm), and Metal2-TopMetal1
gives zero overflow at 3.0 mm. TopMetal1 carries little of the demand (945 of 2.27 M units), so the gain is not only extra
capacity: the routability-driven placement also differs between the two runs because it reads the layer setting.
TopMetal2 was not needed as a signal layer and stays power-only. Using TopMetal1 for signals is a supported use of a
ROUTING layer of this process, but its wide pitch and the thick-metal rules make it a choice the foundry rule check (DRC)
must confirm; that check has not been run (section 6).

## 4. Screens: placement + global routing (15 congestion iterations), no CTS

All four use routability-driven placement. Overflow is the FastRoute final congestion report; "regions" lists the 400 um
squares with overflow (x,y index from the lower-left corner; the full per-region counts are in each `summary.json`).
Timing is from placement / global-route parasitics, typ corner, before CTS and before any repair after global routing.

| Run | Core (um) | Util | Top layer | Overflow total | Per layer | Regions with overflow | Place WNS / TNS (ns) | Hold viol. (place) |
|---|---|---:|---|---:|---|---|---|---:|
| `screen_sides3000_m5` | 3000 | 58 % | Metal5 | 817 | M3 5, M4 266, M5 546 | x 400-1200 and 2000-2800 (inner edges of the two macro bands) | -4.92 / -238.4 | 534 |
| `screen_sides3000_tm1` | 3000 | 58 % | TopMetal1 | **0** | all 0 | none | -4.61 / -232.2 | 527 |
| `screen_sides2800_m5` | 2800 | 66 % | Metal5 | 1,909 | M1 2, M3 39, M4 375, M5 1,493 | same bands, wider | -5.84 / -244.3 | 613 |
| `screen_ring2800_tm1` | 2800 | 66 % | TopMetal1 | 23 | M3 2, M4 13, M5 6, TM1 2 | 4 squares | -3.97 / -205.9 | 470 |

Reference (phase 1, same netlist): rows 2.8 mm: 153,965 / 109,285; rows 3.4 mm: 57,108.

Design area (cells + macros) 5.19-5.21 mm2 in every run.

## 5. Full-flow attempts 4-6 (placement, CTS, global routing, incremental repair, detailed routing)

Die = core + 2 x 17.5 um, no pad ring. Timing: typ corner, global-route parasitics after the incremental repair;
"viol." = violating endpoints.

| | Attempt 4 | Attempt 5 | Attempt 6 |
|---|---|---|---|
| Floorplan | `sides`, rotated R90 / R270 | `edgecols`, R0 (unrotated) | `sides`, rotated, `SNAP=1` |
| Core | 3000 um | 3000 um | 3000 um |
| Signal layers | Metal2-TopMetal1 | Metal2-TopMetal1 | Metal2-TopMetal1 |
| Placement WNS / TNS / viol. | -4.61 / -232.2 / 62 | -5.40 / -289.2 / 69 | -5.07 / -261.6 / 62 |
| After CTS + repair WNS / TNS | -2.22 / -122.1 (hold 0) | -2.50 / -153.5 (hold 0) | -2.14 / -116.8 (hold 0) |
| Global route overflow (after CTS) | **0** | 13,406 (Metal4 10,091) | **0** |
| Before / after post-GRT repair: WNS | -5.15 / -3.92 | not run | -4.35 / -3.70 |
| TNS | -374.6 / -289.4 | | -307.5 / -242.4 |
| setup viol. | 128 / 125 | | 122 / 96 |
| hold viol. (worst) | 203 (-0.31) / 0 (+0.05) | | 114 (-0.31) / 0 (+0.05) |
| Design area, util. (after repair) | 5,273,366 um2, 59 % | 5,143,370 um2 (screen), 57 % | 5,276,636 um2, 60 % |
| Detailed routing | stopped in iteration 0 (50 %, 156,075 violations) | not attempted | 6a: iteration 0 359,188; stopped in iteration 1. 6b (via-in-pin): iteration 0 359,188 (identical), pass 1 215,400; stopped for root-cause analysis (section 6) |

**Attempt 4.** Global routing was clean, but TritonRoute reported DRT-0418 ("has no pins on routing grid") on the
rotated macros. The message limit was reached at 1,000. A 90-degree rotation turns the bottom-edge pin row into a
column along a vertical edge, while Metal2 is a vertical layer. Global routing does not model pin access, so its 0
overflow did not predict this. The run was stopped by the operator.

**Attempt 5 (`edgecols`).** The macros stay in R0 and are stacked in one column at each side edge, with a channel
under each pin edge opening horizontally toward the core. Global routing is worse: the Metal5-only screen gives 10,813
overflow, and the TopMetal1 run gives 13,406 after CTS. The overflow sits in the middle of both columns
(x 0-1200 and 2000-3200 um, y 800-2000 um). Cells placed in the channels between stacked macros have no vertical path
past the macros, because Metal1-Metal4 are blocked there. The run was stopped before detailed routing.

**Pin-grid check (`SNAP=1`).** Each rotated macro is shifted in x, by less than one track, so that a Metal2 track runs
through its pin column. The TritonRoute pin-access check on the floorplan went from 1,001+ DRT-0418 warnings to 0
(`results/vzp1_pnr/pincheck_sides_snap/`).

**Attempt 6 (`sides` + `SNAP=1`).** Global routing after CTS: 0 overflow. Usage per layer: Metal2 40.0 %,
Metal3 34.0 %, Metal4 9.1 %, Metal5 11.0 %, TopMetal1 0.7 %.

Detailed-routing iteration 0 ended with 359,188 violations:

| Violation | Count | Layer |
|---|---:|---|
| Short | 193,386 | Metal2 |
| Spacing | 66,052 | Metal2 |
| Recheck | 34,931 | Metal2 |
| Short | 26,261 | Metal3 |
| Recheck | 23,081 | Metal3 |
| Other layers | a few thousand each | |

Global routing had Metal2 at only 40 % use, so this is local pin access, not capacity. A rotated macro puts all
~344 pins in one column, so any Metal2 wire that runs along the column passes its neighbours.

**Worst setup path (attempts 4 and 6).** The path is logic-dominated: more than 150 cells of 0.05-0.2 ns each, ending
at the inputs of the 256x64 result SRAM `u_res` at the 30 ns core clock. Moving the macro cannot fix it. It needs a
pipeline register in the RTL (epilogue to result-SRAM path) or a slower core clock. The link clock (20 ns, worst
+18.4 ns) and the JTAG clock are met.

## 6. Root cause of the detailed-routing violations (attempt 6b, pass 1 report)

Source: `results/vzp1_pnr/attempt6b_via_in_pin/drt.drc.pass1.rpt.gz` (TritonRoute report after pass 1, 215,400
violations), analysed with `physical/vzp1_drc_clusters.py`. The output is `pass1_clusters.json`.

**Violations by type and layer:**

| Type / layer | Count |
|---|---:|
| Short / Metal2 | 143,483 |
| Metal Spacing / Metal2 | 53,786 |
| Short / Metal3 | 13,453 |
| Short / Metal5 | 1,937 |
| Short / Metal4 | 1,549 |
| Everything else | < 1,200 |

Every Metal2 short is between two signal nets; 3,435 of them involve VDD or VSS. 73,400 shorts are 0.20 x 0.20 um,
which is the Metal2 wire width: two Metal2 shapes overlapping (a wire and a via pad or jog).

**1. Clusters.** On a 50 um grid, 214,454 violations (99.6 %) form one connected region, from (22, 34) to
(2916, 3011) um, i.e. the whole standard-cell area. The four equal jumps seen during iteration 0 were batch
boundaries of TritonRoute's progress counter, not four spatial clusters. The next clusters are small:

| Count | Region (um) |
|---:|---|
| 588 | 375-443, 46-496 |
| 231 | 2781-2912, 1581-1755 |
| 66 | 1029-1043, 67-194 |
| 17 or fewer | the rest |

Densest 250 um squares:

| Square (x, y, um) | Violations | Local cell utilisation |
|---|---:|---:|
| 2250-2500, 750-1000 | 9,294 | 0.75 |
| 2250-2500, 1000-1250 | 7,500 | 0.74 |
| 250-500, 1000-1250 | 4,896 | 0.72 |
| 1250-1500, 1000-1250 | 4,754 | 0.84 |

These sit in the channels between macro lanes and in the core centre.

**2. By macro and pin.** Only 17,974 violations (8 %) lie on a macro or within 30 um of one. Almost all of those are
outside the macro outline: for example 43 of 2,639 at `u_codes lb[0] col[3]`, which is the worst macro. Between 0
and 7 per macro name a macro pin or the macro instance. Inside the outlines there are a few hundred per macro, at
most (446 at `u_wm`, 513 at `u_am`), mostly Metal5 over the macro. Per-macro counts by type and layer are in
`pass1_clusters.json`.

**3. Genuine or configuration?** These are genuine Metal2 routing conflicts in the standard-cell area, not macro pin
access and not a LEF error. The evidence:

- The macro LEF allows R90 (`SYMMETRY X Y R90`).
- With `SNAP=1` no pin is off the routing grid (DRT-0418: 0).
- Via-in-pin changed nothing (iteration 0 was identical, 359,188), and that is expected: the macro OBS on Metal1 and
  Metal3 is one rectangle over the whole macro, so a Metal2 pin can only be left on Metal2.
- Violation density follows local cell utilisation (Pearson r = 0.73 over 134 squares of 250 um):

  | Local utilisation | Mean violations per square |
  |---|---:|
  | below 0.41 | 169 |
  | 0.41-0.65 | 986 |
  | 0.66-0.72 | 2,046 |
  | 0.73-0.84 | 3,200 |

Two flow settings let Metal2 overload:

- **Global-router reserve.** The IHP platform `fastroute.tcl` reserves only 5 % of every layer
  (`set_global_routing_layer_adjustment ... 0.05`), and the global router does not count the Metal2 used to reach
  standard-cell pins (cell pins are on Metal1, and Metal1 is not a routing layer). So global routing put 40 % of
  Metal2 into wires, while Metal4 was 9 %, Metal5 11 % and TopMetal1 1 % used.
- **Local density.** The placement target was 0.60, but local utilisation reached 0.84.

No manufacturing rule is involved, and none is changed.

**Check for a systematic fault** (requested by an independent review before any long run):

| Check | Result | Conclusion |
|---|---|---|
| Pin-access stage | 119 unique instances, "Complete pin access", no unreachable-pin errors, DRT-0418 = 0 | pin access succeeds |
| Track vs. site grid | Metal2 tracks pitch 0.48, offset 0; CoreSite 0.48 x 3.78 | tracks are aligned with cell sites |
| PDN on Metal2 | none: the std-cell rails are Metal1 follow-pins; the stripes are on TopMetal1/2 | no Metal2 power straps to short against |
| Who shorts with whom | 143,483 Metal2 shorts over 65,279 distinct net pairs, at most 53 per pair; only 422 pairs have 10 or more; 2.4 % involve VDD/VSS | spread across the design, not one repeated pattern |
| Position | 77 % of shorts start at x = 0.38 mod 0.48, which is a 0.20 um wire centred on a Metal2 track | on-track wires of two nets crossing: router congestion, not off-grid geometry |

Conclusion: Metal2 congestion in the dense standard-cell rows. Iteration-0 shorts in TritonRoute are wires the router has
not yet separated.

**Revised plan** after the review. Most of the expected gain comes from padding; the reservation is the secondary change.

1. Padding of 1 site in both global and detailed placement, at the same 0.60 density target, plus the 50/30 reservation.
2. Check effective and local utilisation and legalisation after placement, before CTS. Stop if effective utilisation
   exceeds about 0.75 or legalisation fails.
3. Detailed routing: one iteration only. Compare with the 359,188 of attempts 6/6b at iteration 0.
4. Go on to a full run only if the count is at least 30 % lower.
5. Disk: about 1.1 GB free. Space has to be made before the run; the owner decides which intermediate databases may be
   compressed or removed.

**4. Smallest targeted correction (plan).** Floorplan, macro orientation, all units and all SRAM stay unchanged.

| # | Change | Kind | Measured so far |
|---|---|---|---|
| 1 | Global-router reserve 50 % on Metal2 and 30 % on Metal3; other layers unchanged | router guidance | Global-route-only re-run on the attempt 6 placement (`results/vzp1_pnr/grt_reserve_check/`). Metal2 demand 946,829 -> 591,772 (-37.5 %). Metal4 use 9.5 % -> 24.3 %, Metal5 11.3 % -> 18.3 %. Overflow stays 0. Wirelength +0.9 %. |
| 2 | Cell padding: 1 site on each side of every standard cell (`set_placement_padding -global`) | placement | To cap local utilisation (the 0.73-0.84 squares hold most violations). Not yet measured. |

Verification, bounded to at most about 4.5 h:

1. Re-run placement, CTS and global routing with changes 1 and 2 (about 1.3 h).
2. Run one detailed-routing pass (`DRT_ITERS=1`, about 2.7 h).
3. Compare its count with the 359,188 of attempts 6 / 6b at the same stage.

The full convergence run (more than 10 h) starts only if that single pass falls substantially. Otherwise the next
lever is a larger core (3.2-3.4 mm), which lowers utilisation; that is also not a rule change.

## 6b. Attempt 7: padding + global-router reservation (bounded validation run, owner-approved)

Configuration: attempt 6 (sides, 3.0 mm core, TopMetal1, SNAP=1, density 0.60), plus:

- cell padding of 1 site on each side, in global and detailed placement;
- `set_global_routing_layer_adjustment` 0.50 on Metal2 and 0.30 on Metal3, re-applied after `fastroute.tcl`.

Same netlist, all 22 SRAM macros and all units; no design rule changed. Results are in
`results/vzp1_pnr/attempt7_pad_reserve/`. All values are P&R-EST, measured by OpenROAD on this run.

| Item | Attempt 6 | Attempt 7 |
|---|---:|---:|
| Utilisation, std cells / core outside macros | 0.50-0.52 | 0.502 |
| Effective utilisation with padding (gate 0.75) | - | 0.627 (passed) |
| Design area | 5,276,636 um2, 60 % | 5,272,712 um2, 59 % |
| WNS / TNS after placement | -5.07 / -261.63 ns | -5.60 / -279.64 ns |
| WNS / TNS after CTS | -2.14 / -116.8 ns | -5.09 / -342.26 ns (93 setup endpoints, hold 0) |
| Global routing overflow | 0 | **281,934** |
| Overflow by layer | 0 | Metal1 28,057 (resource 0), Metal2 55,912, Metal3 79,240, Metal4 72,779, Metal5 43,211, TopMetal1 2,735 |
| Routing demand | 2.34 M (with the 50/30 reserve, GRT-only check) | 4.52 M |
| Global-route wirelength | 19.46 M um | 37.78 M um |
| Missing routes to pins (GRT-0026) | 0 | more than 1,000 |
| WNS / TNS on global-route parasitics, before repair | -4.35 ns | -21.14 / -2,329.63 ns (642 setup, 418 hold endpoints) |
| Detailed routing | 359,188 (iteration 0) | **not run** |

Global routing needed FastRoute's "hard benchmark" extra run; that took about 2.5 h. The run was stopped after
global routing, at about 4.5 h, before the repair re-route. The project directive runs detailed routing only once
global routing is feasible, and with 282k overflow and unrouted pins one detailed-routing pass could not be compared
meaningfully with the baseline. Nothing was deleted. The placement can be regenerated from the scripts (about 1.3 h).

**Where the overflow is.** Congested gcells by 500 um square:

- 37,791 congested gcells in total;
- almost all in y 0-1500 um, at x 500-1500 and x 2000-3000;
- that is the two lower rows of macro lanes and the narrow (about 120 um) channels between and beside them;
- the upper half of the die is almost clean.

**Interpretation.**

- The reservation alone does not cause the overflow. On the attempt 6 placement, the same 50/30 reservation gave 0
  overflow (section 6, `results/vzp1_pnr/grt_reserve_check/`).
- Padding does. Padding inflates the cell clusters that serve the SRAMs. These clusters sit in the lower macro bands,
  so their cells spread into the narrow channels between macro lanes. There, the vertical capacity is already limited
  by the macros, and with Metal2 at 50 % it is not enough.

Conclusion: the combination makes routability worse. The padding part is rejected for this floorplan.

**Next options (for owner review; none started):**

1. Reservation only (no padding), on the attempt 6 placement, then exactly one detailed-routing pass. Cost: about
   0.5 h of global routing and repair plus about 2.7 h for the pass. The global route is already measured feasible
   (0 overflow).
2. Placement blockages in the narrow channels between the macro lanes (`create_blockage` / partial blockage), so that
   no standard cells sit where there is no vertical routing. Floorplan only; no function is removed.
3. A larger core (3.2-3.4 mm) to lower the local cell density near the macro bands.

## 7. DRC / LVS

Not run. There is no routed design without violations to check: detailed routing has not converged.

Availability:

- The official IHP SG13G2 KLayout DRC and LVS runners are public. They are part of IHP-Open-PDK (Apache-2.0):
  `ihp-sg13g2/libs.tech/klayout/tech/drc/run_drc.py` and `.../lvs/run_lvs.py`. Only the README and the runner script
  were downloaded, into a separate scratch folder; they are not executed and not copied into the project.
- They need KLayout 0.30.x. The conda package is about 314 MB to download, about 1 GB installed. They also need the
  standard-cell and SRAM GDS files.
- This container has about 1.1 GB of free disk while the routing databases are kept. That is the blocker for DRC/LVS
  here, after the routing result itself.

Only the official IHP decks will be used; no rule is relaxed.

## 8. What is still open (not silicon-ready)

- Detailed routing to zero TritonRoute violations (plan in section 6).
- Then GDS merge, KLayout DRC and LVS with the official IHP decks, antenna, density / fill, seal ring.
- The pad ring (IHP `sg13g2_io`); the die figures above are core-only.
- Setup timing at 30 ns: WNS -3.7 ns on a logic-dominated path into the result SRAM. This needs an RTL pipeline
  stage; it is a design change for the owner to decide.
- Slow-corner SRAM libraries (not in the downloaded set).
- IR drop / EM analysis.
- Post-route extraction (SPEF) and sign-off STA.
