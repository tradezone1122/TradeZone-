# global-routing-only check on attempt 6 placement: per-layer reservation (router guidance, no design rule changed)
set plat $::env(PLAT)
read_lef $plat/sg13g2_tech.lef; read_lef $plat/sg13g2_stdcell.lef
foreach l [glob $plat/RM_IHPSG13_1P_*.lef] { read_lef $l }
read_db $::env(ODB)
if {$::env(DENSITY) == 1} {
  set blk [ord::get_db_block]; array set c {}; array set a {}
  foreach i [$blk getInsts] { set m [$i getMaster]; if {[$m isBlock]} continue
    set b [$i getBBox]; set k "[expr [$b xMin]/250000],[expr [$b yMin]/250000]"
    if {![info exists a($k)]} { set a($k) 0 }; set a($k) [expr $a($k) + double([$m getWidth])*[$m getHeight]/1e6] }
  set f [open $::env(OUT)/cell_area_per_250um.txt w]; foreach k [lsort [array names a]] { puts $f "$k [format %.0f $a($k)]" }; close $f
}
set_routing_layers -signal Metal2-TopMetal1
set_global_routing_layer_adjustment Metal2-TopMetal1 0.05
set_global_routing_layer_adjustment Metal2 $::env(ADJ2)
set_global_routing_layer_adjustment Metal3 $::env(ADJ3)
global_route -allow_congestion -verbose -congestion_report_file $::env(OUT)/congestion.rpt
