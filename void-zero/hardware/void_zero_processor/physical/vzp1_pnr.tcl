# VZP-1 core place & route with OpenROAD (IHP SG13G2, typ corner for optimisation, slow corner reported).
# Inputs (environment): PLAT (dir with sg13g2_tech.lef, sg13g2_stdcell.lef, RM_*.lef, *.lib, setRC.tcl, pdn.tcl,
#   global_connect.tcl, tapcell.tcl, make_tracks.tcl), NETLIST (synth_vzp1.sh output), OUT, DIE_UM (square die edge,
#   core-only: no pad ring; the pad ring is planned in VZP1_AREA_AND_TIMING_REPORT.md), STAGE (place | cts | grt | route: last stage run), PHYS (this directory),
#   FROM (optional: place | cts | grt: resume from $OUT/<FROM>.odb instead of starting from the netlist).
set here $::env(PHYS)   ;# this directory (vzp1.sdc)
set plat $::env(PLAT); set out $::env(OUT); set die $::env(DIE_UM); set stage $::env(STAGE)
set ::env(MIN_ROUTING_LAYER) Metal2; set ::env(MAX_ROUTING_LAYER) Metal5
proc rpt {name} { if {[catch {rpt_ $name} e]} { puts "report $name failed: $e" } }
proc rpt_ {name} {
    global out
    report_tns > $out/$name.tns.rpt; report_wns >> $out/$name.tns.rpt
    report_checks -path_delay max -group_count 5 -format full_clock_expanded > $out/$name.max.rpt
    report_checks -path_delay min -group_count 3 > $out/$name.min.rpt
    report_power > $out/$name.power.rpt
    set f [open $out/$name.tns.rpt]; puts "== $name: [string map {"\n" " "} [read $f]]"; close $f
    report_design_area
}
set from [expr {[info exists ::env(FROM)] ? $::env(FROM) : ""}]
read_lef $plat/sg13g2_tech.lef
read_lef $plat/sg13g2_stdcell.lef
foreach l [glob $plat/RM_IHPSG13_1P_*.lef] { read_lef $l }
read_liberty $plat/sg13g2_stdcell_typ_1p20V_25C.lib
foreach l [glob $plat/RM_IHPSG13_1P_*_typ_1p20V_25C.lib] { read_liberty $l }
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
set m 17.5
initialize_floorplan -die_area "0 0 $die $die" -core_area "$m $m [expr $die - $m] [expr $die - $m]" -site CoreSite
source $plat/make_tracks.tcl
place_pins -hor_layers Metal3 -ver_layers Metal2 -corner_avoidance 20 -min_distance 2
# macros: deterministic placement in rows of up to 3, largest first. Every IHP RM macro has all its signal pins on the
# bottom edge (Metal2), so each row gets a channel of MACRO_CH um (default 150) below it for the cells and wires that
# connect to those pins. (First layout: 3 columns with 40 um gaps -> 153,965 global-routing overflow, all in the macro
# area: results/vzp1_pnr/summary.json.) cut_rows removes the rows under the macros.
set blk [ord::get_db_block]
set dbu [[ord::get_db_tech] getDbUnitsPerMicron]
set ch [expr {[info exists ::env(MACRO_CH)] ? $::env(MACRO_CH) : 150.0}]
set macros {}
foreach inst [$blk getInsts] { if {[[$inst getMaster] isBlock]} { lappend macros $inst } }
set macros [lsort -command {apply {{a b} {expr {[[$b getMaster] getHeight] - [[$a getMaster] getHeight]}}}} $macros]
set gap 60.0; set x0 [expr $m + 30.0]; set y [expr $m + $ch]
set x $x0; set rowh 0; set k 0
foreach inst $macros {
    set w [expr double([[$inst getMaster] getWidth]) / $dbu]; set h [expr double([[$inst getMaster] getHeight]) / $dbu]
    if {$k == 3 || $x + $w > $die - $m - 30.0} { set y [expr $y + $rowh + $ch]; set x $x0; set rowh 0; set k 0 }
    $inst setLocation [expr round($x * $dbu)] [expr round($y * $dbu)]
    $inst setOrient R0
    $inst setPlacementStatus FIRM
    puts "macro [$inst getName] at ($x, $y) [format %.1f $w] x [format %.1f $h]"
    set x [expr $x + $w + $gap]; if {$h > $rowh} { set rowh $h }; incr k
}
source $plat/tapcell.tcl
source $plat/global_connect.tcl
global_connect
source $plat/pdn.tcl
pdngen
set_dont_use {sg13g2_lgcp_1 sg13g2_sighold sg13g2_slgcp_1 sg13g2_dfrbp_2}
global_placement -density 0.65 -timing_driven
estimate_parasitics -placement
repair_design
repair_tie_fanout -separation 5 sg13g2_tielo/L_LO
repair_tie_fanout -separation 5 sg13g2_tiehi/L_HI
detailed_placement
check_placement -verbose
write_db $out/place.odb
rpt place
}
if {$stage == "place"} { exit }
if {$from == "" || $from == "place"} {
clock_tree_synthesis -root_buf sg13g2_buf_8 -buf_list {sg13g2_buf_4 sg13g2_buf_8} -sink_clustering_enable
set_propagated_clock [all_clocks]
estimate_parasitics -placement
repair_timing -setup -setup_margin 0.0
repair_timing -hold -hold_margin 0.05
detailed_placement
check_placement
rpt cts
write_db $out/cts.odb
}
if {$stage == "cts"} { exit }
if {$from != "grt"} {
source $plat/fastroute.tcl
global_route -congestion_report_file $out/congestion.rpt -allow_congestion
estimate_parasitics -global_routing
rpt grt
write_db $out/grt.odb
}
if {$stage == "grt"} { exit }
detailed_route -output_drc $out/drt.drc.rpt -verbose 0 -droute_end_iter 20
write_def $out/route.def
write_db $out/route.odb
puts "DRC violations: [exec grep -c violation $out/drt.drc.rpt]"
