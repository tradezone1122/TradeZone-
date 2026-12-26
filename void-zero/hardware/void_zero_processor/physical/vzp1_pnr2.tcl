# VZP-1 place & route, second generation (OpenROAD, IHP SG13G2). Keeps vzp1_pnr.tcl (runs 1-3) unchanged for
# comparison. Changes: periphery macro floorplans with pin-facing orientation chosen from the macro's own pins,
# placement halos, a macro power grid (and the VDD! / VDDARRAY! / VSS! macro power pins connected: runs 1-3 left them
# unconnected), selectable top signal layer, routability-driven placement, a fast congestion "screen" stage, per-layer
# overflow and violation counts.
#
# Environment:
#   PHYS     this directory (vzp1.sdc)            PLAT     IHP lef / lib / tcl directory     OUT  output directory
#   NETLIST  synth_vzp1.sh netlist                CORE_UM  core edge (square); die = core + 2 x 17.5 um
#   FP       rows   : runs 1-3 rows (R0, CH channel below each row), for reference
#            sides  : macros in lanes along the left and right core edges
#            ring   : lanes along all four edges
#            (sides / ring rotate the side macros by 90 degrees: TritonRoute then finds the Metal2 pins off the routing
#            grid, DRT-0418, attempt 4; kept for the record)
#            edgecols: macros NOT rotated (R0, pins on the bottom edge as in the IHP macro), stacked in one column at
#            the left and one at the right core edge, a CH-high channel under each macro; the channels open
#            horizontally toward the core logic, so the pin wires leave on Metal3 / Metal5 without crossing a macro
#   MAXL     top signal routing layer: Metal5 (ORFS IHP default) or TopMetal1
#   DENS     global placement target density (default 0.60)
#   CH       channel between macro lanes / in front of the pin edge, um (default 120)
#   HALO     placement halo around every macro, um (default 10)
#   SNAP     1: snap rotated macros so a Metal2 track runs through their pin column (default 0)
#   STAGE    pa (floorplan + macro pin-access check) | fp (floorplan + power grid only) | place | screen (placement, then a 15-iteration global route without CTS: congestion screening only) |
#            cts | grt | route
#   VIA_IN_PIN 1: allow via-in-pin on Metal2-Metal3 in detailed routing; DRT_ITERS (default 30)
#   FROM     optional checkpoint to resume from: place | cts | grt
set here $::env(PHYS); set plat $::env(PLAT); set out $::env(OUT); set stage $::env(STAGE)
proc envd {n d} { expr {[info exists ::env($n)] ? $::env($n) : $d} }
set core [envd CORE_UM 3000]; set fp [envd FP sides]; set maxl [envd MAXL Metal5]
set snap [envd SNAP 0]; set dens [envd DENS 0.60]; set ch [envd CH 120.0]; set halo [envd HALO 10.0]; set from [envd FROM ""]
set m 17.5; set die [expr $core + 2 * $m]
set ::env(MIN_ROUTING_LAYER) Metal2; set ::env(MAX_ROUTING_LAYER) $maxl
puts "VZP1PNR2 snap=$snap fp=$fp core=$core die=$die maxl=$maxl dens=$dens ch=$ch halo=$halo stage=$stage from=$from"

# nets typed POWER / GROUND that are not special and have no terminals (yosys left an empty net "zero_"):
# TritonRoute refuses them (DRT-0305); they carry nothing, so they are re-typed SIGNAL (nothing is removed)
proc retype_empty_pg {} {
    foreach n [[ord::get_db_block] getNets] {
        set t [$n getSigType]
        if {($t == "GROUND" || $t == "POWER") && ![$n isSpecial] && [llength [$n getITerms]] == 0 && [llength [$n getBTerms]] == 0} {
            puts "re-typing empty net [$n getName] ($t) as SIGNAL"; $n setSigType SIGNAL
        }
    }
}
proc rpt {name} { if {[catch {rpt_ $name} e]} { puts "report $name failed: $e" } }
proc rpt_ {name} {
    global out
    report_tns > $out/$name.tns.rpt; report_wns >> $out/$name.tns.rpt
    report_worst_slack -max >> $out/$name.tns.rpt; report_worst_slack -min >> $out/$name.tns.rpt
    set sv [sta::endpoint_violation_count max]; set hv [sta::endpoint_violation_count min]
    set f [open $out/$name.tns.rpt a]; puts $f "setup_violating_endpoints $sv"; puts $f "hold_violating_endpoints $hv"; close $f
    report_checks -path_delay max -group_count 5 -fields {fanout cap slew} > $out/$name.max.rpt
    report_checks -path_delay min -group_count 3 > $out/$name.min.rpt
    report_power > $out/$name.power.rpt
    set f [open $out/$name.tns.rpt]; puts "== $name: [string map {"\n" " "} [read $f]]"; close $f
    report_design_area
}

read_lef $plat/sg13g2_tech.lef
read_lef $plat/sg13g2_stdcell.lef
foreach l [glob $plat/RM_IHPSG13_1P_*.lef] { read_lef $l }
read_liberty $plat/sg13g2_stdcell_typ_1p20V_25C.lib
foreach l [glob $plat/RM_IHPSG13_1P_*_typ_1p20V_25C.lib] { read_liberty $l }

# ---------------------------------------------------------------- macro floorplans
# face of an instance that holds its signal pins (taken from the A_DIN[0] pin after orientation): L R B T
proc pin_face {inst} {
    set pb [[$inst findITerm {A_DIN[0]}] getBBox]; set ib [$inst getBBox]
    set px [expr ([$pb xMin] + [$pb xMax]) / 2.0]; set py [expr ([$pb yMin] + [$pb yMax]) / 2.0]
    set d [list [expr $px - [$ib xMin]] L [expr [$ib xMax] - $px] R [expr $py - [$ib yMin]] B [expr [$ib yMax] - $py] T]
    set best [lindex $d 1]; set bd [lindex $d 0]
    foreach {v f} $d { if {$v < $bd} { set bd $v; set best $f } }
    return $best
}
# orientation whose pin face points to the core for a macro on edge side s (L edge -> pins face R, ...)
proc orient_for {inst s} {
    array set want {L R R L B T T B}
    foreach o {R0 MX R90 R270 MY R180 MXR90 MYR90} {
        $inst setOrient $o; $inst setLocation 0 0
        if {[pin_face $inst] == $want($s)} { return $o }
    }
    error "no orientation for side $s"
}
# place the macros of one side in lanes parallel to that edge, from the edge inwards; range lo..hi along the edge (um)
# returns the band depth used (um, including the last channel)
proc place_side {s insts lo hi} {
    global m core ch dbu
    set g 40.0; set depth 0.0; set pos $lo; set lanew 0.0
    foreach inst $insts {
        set o [orient_for $inst $s]; $inst setOrient $o
        set w [expr double([[$inst getMaster] getWidth]) / $dbu]; set h [expr double([[$inst getMaster] getHeight]) / $dbu]
        set len $w; set thk $h
        if {$pos + $len > $hi && $pos > $lo} { set depth [expr $depth + $lanew + $ch]; set pos $lo; set lanew 0.0 }
        # lane coordinate across the edge: from the edge inwards
        switch $s {
            L { set x [expr $m + 20.0 + $depth]; set y $pos }
            R { set x [expr $m + $core - 20.0 - $depth - $thk]; set y $pos }
            B { set x $pos; set y [expr $m + 20.0 + $depth] }
            T { set x $pos; set y [expr $m + $core - 20.0 - $depth - $thk] }
        }
        $inst setLocation [expr round($x * $dbu)] [expr round($y * $dbu)]
        # SNAP=1: a 90-degree rotation puts every signal pin in one column along the edge; shift the macro in x so a
        # Metal2 track (pitch 0.48 um, offset 0) runs through the pin centres (attempt 4 without it: DRT-0418)
        if {$::snap && ($s == "L" || $s == "R")} {
            set pb [[$inst findITerm {A_DIN[0]}] getBBox]; set cx [expr ([$pb xMin] + [$pb xMax]) / 2]
            set tp [expr round(0.48 * $dbu)]; set dx [expr round(double($cx) / $tp) * $tp - $cx]
            $inst setLocation [expr round($x * $dbu) + $dx] [expr round($y * $dbu)]; set x [expr $x + double($dx) / $dbu]
        }
        $inst setPlacementStatus FIRM
        puts "macro [$inst getName] side $s orient $o at ([format %.1f $x], [format %.1f $y]) pins face [pin_face $inst]"
        set pos [expr $pos + $len + $g]; if {$thk > $lanew} { set lanew $thk }
    }
    return [expr $depth + $lanew + $ch]
}
proc place_macros {} {
    global fp m core ch dbu
    set blk [ord::get_db_block]
    set macros {}
    foreach inst [$blk getInsts] { if {[[$inst getMaster] isBlock]} { lappend macros $inst } }
    set macros [lsort -command {apply {{a b} {expr {[[$b getMaster] getHeight] - [[$a getMaster] getHeight]}}}} $macros]
    set lo [expr $m + 30.0]; set hi [expr $m + $core - 30.0]
    if {$fp == "edgecols"} {
        set col(L) {}; set col(R) {}; set i 0
        foreach inst $macros { lappend col([expr {$i % 2 ? "R" : "L"}]) $inst; incr i }
        foreach s {L R} {
            set y [expr $m + 20.0]
            foreach inst $col($s) {
                set w [expr double([[$inst getMaster] getWidth]) / $dbu]; set h [expr double([[$inst getMaster] getHeight]) / $dbu]
                set y [expr $y + $ch]
                set x [expr {$s == "L" ? $m + 20.0 : $m + $core - 20.0 - $w}]
                $inst setOrient R0; $inst setLocation [expr round($x * $dbu)] [expr round($y * $dbu)]; $inst setPlacementStatus FIRM
                puts "macro [$inst getName] column $s R0 at ([format %.1f $x], [format %.1f $y]) pins face [pin_face $inst]"
                set y [expr $y + $h]
            }
            if {$y > $m + $core - 20.0} { error "edgecols: column $s needs [expr $y - $m] um > core $core um (lower CH)" }
        }
        return
    }
    if {$fp == "rows"} {
        set gap 60.0; set x0 [expr $m + 30.0]; set y [expr $m + $ch]; set x $x0; set rowh 0; set k 0
        foreach inst $macros {
            set w [expr double([[$inst getMaster] getWidth]) / $dbu]; set h [expr double([[$inst getMaster] getHeight]) / $dbu]
            if {$k == 3 || $x + $w > $m + $core - 30.0} { set y [expr $y + $rowh + $ch]; set x $x0; set rowh 0; set k 0 }
            $inst setOrient R0; $inst setLocation [expr round($x * $dbu)] [expr round($y * $dbu)]; $inst setPlacementStatus FIRM
            puts "macro [$inst getName] rows R0 at ($x, $y) pins face [pin_face $inst]"
            set x [expr $x + $w + $gap]; if {$h > $rowh} { set rowh $h }; incr k
        }
        return
    }
    # the RAM (largest, CPU side) goes to the bottom edge in "ring", else to the left; the rest alternate
    set side(L) {}; set side(R) {}; set side(B) {}; set side(T) {}
    if {$fp == "ring"} { set order {B L R T}; set quota(B) 5; set quota(L) 6; set quota(R) 6; set quota(T) 5 } else {
        set order {L R}; set quota(L) 11; set quota(R) 11 }
    set i 0
    foreach inst $macros {
        while 1 { set s [lindex $order [expr $i % [llength $order]]]; incr i; if {[llength $side($s)] < $quota($s)} break }
        lappend side($s) $inst
    }
    set dl [place_side L $side(L) $lo $hi]; set dr [place_side R $side(R) $lo $hi]
    if {$fp == "ring"} {
        set lo2 [expr $m + 20.0 + $dl]; set hi2 [expr $m + $core - 20.0 - $dr]
        place_side B $side(B) $lo2 $hi2; place_side T $side(T) $lo2 $hi2
    }
}

if {$from != ""} {
    read_db $out/$from.odb
    read_sdc $here/vzp1.sdc
    source $plat/setRC.tcl
    if {$from != "place"} { set_propagated_clock [all_clocks] }
} else {
read_verilog $::env(NETLIST)
link_design vzp1_top
read_sdc $here/vzp1.sdc
source $plat/setRC.tcl
initialize_floorplan -die_area "0 0 $die $die" -core_area "$m $m [expr $die - $m] [expr $die - $m]" -site CoreSite
source $plat/make_tracks.tcl
set dbu [[ord::get_db_tech] getDbUnitsPerMicron]
place_pins -hor_layers Metal3 -ver_layers Metal2 -corner_avoidance 20 -min_distance 2
place_macros
set_global_routing_layer_adjustment Metal2-$maxl 0.05
# ADJ2 / ADJ3: extra global-router reservation on Metal2 / Metal3 (router guidance only; no design rule changes).
# Re-applied after every source of fastroute.tcl, which resets all layers to 0.05.
proc apply_adj {} {
    if {[info exists ::env(ADJ2)]} { set_global_routing_layer_adjustment Metal2 $::env(ADJ2); puts "GRT adjustment Metal2 $::env(ADJ2)" }
    if {[info exists ::env(ADJ3)]} { set_global_routing_layer_adjustment Metal3 $::env(ADJ3); puts "GRT adjustment Metal3 $::env(ADJ3)" }
}
apply_adj
set_routing_layers -signal Metal2-$maxl
cut_rows -halo_width_x $halo -halo_width_y $halo
# power: the standard-cell grid of the IHP platform, plus the macro power pins and a macro grid
source $plat/global_connect.tcl
add_global_connection -net {VDD} -pin_pattern {^VDD!$} -power
add_global_connection -net {VDD} -pin_pattern {^VDDARRAY!$} -power
add_global_connection -net {VSS} -pin_pattern {^VSS!$} -ground
global_connect
source $plat/pdn.tcl
set rm_cells {RM_IHPSG13_1P_64x64_c2_bm_bist RM_IHPSG13_1P_256x64_c2_bm_bist RM_IHPSG13_1P_1024x64_c2_bm_bist}
# macro Metal4 power pins: unrotated macros (pins vertical) -> Metal5 straps -> TopMetal1; rotated macros (pins
# horizontal) -> TopMetal1 straps directly
define_pdn_grid -macro -name {mac_v} -cells $rm_cells -voltage_domains {CORE} -orient {R0 R180 MX MY} -halo {2 2 2 2} -grid_over_boundary
add_pdn_stripe -grid {mac_v} -layer {Metal5} -width {2.0} -pitch {20.0} -offset {4.0}
add_pdn_connect -grid {mac_v} -layers {Metal4 Metal5}
add_pdn_connect -grid {mac_v} -layers {Metal5 TopMetal1}
define_pdn_grid -macro -name {mac_h} -cells $rm_cells -voltage_domains {CORE} -orient {R90 R270 MXR90 MYR90} -halo {2 2 2 2} -grid_over_boundary
add_pdn_stripe -grid {mac_h} -layer {TopMetal1} -width {2.2} -pitch {20.0} -offset {4.0}
add_pdn_connect -grid {mac_h} -layers {Metal4 TopMetal1}
add_pdn_connect -grid {mac_h} -layers {TopMetal1 TopMetal2}
pdngen
foreach n {VDD VSS} { if {[catch {check_power_grid -net $n -error_file $out/pg_$n.rpt} e]} { puts "check_power_grid $n: $e" } else { puts "check_power_grid $n: done" } }
if {$stage == "fp"} { exit }
if {$stage == "pa"} {
    # macro pin access only (std cells not placed yet): count terms TritonRoute cannot reach on grid
    retype_empty_pg
    if {[catch {pin_access -bottom_routing_layer Metal2 -top_routing_layer $maxl -verbose 1} e]} { puts "pin_access: $e" }
    exit
}
set_dont_use {sg13g2_lgcp_1 sg13g2_sighold sg13g2_slgcp_1 sg13g2_dfrbp_2}
# PAD: cell padding in sites on each side of every standard cell, used by global and detailed placement
set pad [envd PAD 0]
if {$pad > 0} { set_placement_padding -global -left $pad -right $pad; puts "placement padding $pad site(s) each side" }
global_placement -density $dens -timing_driven -routability_driven
estimate_parasitics -placement
repair_design
repair_tie_fanout -separation 5 sg13g2_tielo/L_LO
repair_tie_fanout -separation 5 sg13g2_tiehi/L_HI
detailed_placement
check_placement -verbose
# effective utilisation with padding (cell area incl. padding / core area outside macros and halos)
set site_w [[[lindex [[ord::get_db_block] getRows] 0] getSite] getWidth]
set ca 0.0; set capad 0.0; set ma 0.0
foreach i [[ord::get_db_block] getInsts] { set m [$i getMaster]
  if {[$m isBlock]} { set ma [expr $ma + double([$m getWidth])*[$m getHeight]]; continue }
  if {[$m isFiller]} continue
  set ca [expr $ca + double([$m getWidth])*[$m getHeight]]; set capad [expr $capad + double([$m getWidth] + 2*$pad*$site_w)*[$m getHeight]] }
set d2 [expr double($dbu)*$dbu]; set coreA [expr double($core)*$core*$d2]
set eff [expr $capad/($coreA - $ma)]
puts [format "UTIL cells %.0f um2, with padding %.0f um2, macros %.0f um2, core %.0f um2: util %.3f, effective util %.3f" [expr $ca/$d2] [expr $capad/$d2] [expr $ma/$d2] [expr $coreA/$d2] [expr $ca/($coreA-$ma)] $eff]
if {$eff > [envd UTIL_GATE 1.0]} { puts "UTIL_GATE: effective utilisation $eff exceeds [envd UTIL_GATE 1.0]; stopping before CTS"; write_db $out/place.odb; exit }
if {[envd CKPT 1]} { write_db $out/place.odb }
rpt place
}
proc grt {iters} {
    global plat out
    source $plat/fastroute.tcl
    apply_adj
    if {$iters > 0} {
        global_route -congestion_report_file $out/congestion.rpt -allow_congestion -verbose -congestion_iterations $iters
    } else {
        global_route -congestion_report_file $out/congestion.rpt -allow_congestion -verbose
    }
}
if {$stage == "place"} { exit }
if {$stage == "screen"} { grt 15; estimate_parasitics -global_routing; rpt screen; exit }
if {$from == "" || $from == "place"} {
clock_tree_synthesis -root_buf sg13g2_buf_8 -buf_list {sg13g2_buf_4 sg13g2_buf_8} -sink_clustering_enable
set_propagated_clock [all_clocks]
estimate_parasitics -placement
repair_timing -setup -setup_margin 0.0
repair_timing -hold -hold_margin 0.05
detailed_placement
check_placement
rpt cts
if {[envd CKPT 1]} { write_db $out/cts.odb }
}
if {$stage == "cts"} { exit }
if {$from != "grt"} {
grt 0
estimate_parasitics -global_routing
rpt grt_pre_repair
# timing / hold repair on global-route parasitics, with incremental re-route of the changed nets (as the ORFS flow)
global_route -start_incremental
repair_design
repair_timing -setup -setup_margin 0.0
repair_timing -hold -hold_margin 0.05
detailed_placement
global_route -end_incremental -allow_congestion -congestion_report_file $out/congestion_post_repair.rpt
check_placement
estimate_parasitics -global_routing
rpt grt
write_db $out/grt.odb
}
if {$stage == "grt"} { exit }
retype_empty_pg
# VIA_IN_PIN=1: allow a Via2 straight on a Metal2 pin so a wire can leave a rotated macro's pin column on Metal3
# (horizontal, away from the edge) instead of stepping along the column on Metal2 (attempt 6: Metal2 shorts)
set drt_extra {}
if {[envd DRC_STEP 0] > 0} { lappend drt_extra -drc_report_iter_step [envd DRC_STEP 0] }
if {[envd VIA_IN_PIN 0]} { lappend drt_extra {*}{-via_in_pin_bottom_layer Metal2 -via_in_pin_top_layer Metal3} }
detailed_route -output_drc $out/drt.drc.rpt -verbose 1 -droute_end_iter [envd DRT_ITERS 30] -bottom_routing_layer Metal2 -top_routing_layer $maxl {*}$drt_extra
write_db $out/route.odb
if {[envd DEF 1]} { write_def $out/route.def }
set nv 0; catch { set nv [exec grep -c "violation type" $out/drt.drc.rpt] }
puts "DRC violations (TritonRoute): $nv"
estimate_parasitics -global_routing
rpt route
