# VZP-1 STA on a saved OpenROAD database (env: PLAT, PHYS, ODB, OUT, PROP = 1 after CTS, PAR = placement | grt,
# LIB = typ | slow). Writes endpoint slack list and the worst paths to $OUT/sta_<tag>.*; prints a summary.
set plat $::env(PLAT); set out $::env(OUT); set tag $::env(TAG)
read_lef $plat/sg13g2_tech.lef
read_lef $plat/sg13g2_stdcell.lef
foreach l [glob $plat/RM_IHPSG13_1P_*.lef] { read_lef $l }
if {$::env(LIB) == "slow"} { read_liberty $plat/sg13g2_stdcell_slow_1p08V_125C.lib } else { read_liberty $plat/sg13g2_stdcell_typ_1p20V_25C.lib }
foreach l [glob $plat/RM_IHPSG13_1P_*_typ_1p20V_25C.lib] { read_liberty $l }
read_db $::env(ODB)
read_sdc $::env(PHYS)/vzp1.sdc
source $plat/setRC.tcl
if {$::env(PROP)} { set_propagated_clock [all_clocks] }
if {$::env(PAR) == "grt"} { estimate_parasitics -global_routing } else { estimate_parasitics -placement }
report_checks -path_delay max -group_count 400 -endpoint_count 1 -format end > $out/sta_$tag.ends.rpt
report_checks -path_delay max -group_count 3 -fields {fanout cap slew} > $out/sta_$tag.max.rpt
report_checks -path_delay min -group_count 3 > $out/sta_$tag.min.rpt
report_tns > $out/sta_$tag.sum.rpt
report_wns >> $out/sta_$tag.sum.rpt
report_worst_slack -max >> $out/sta_$tag.sum.rpt
report_worst_slack -min >> $out/sta_$tag.sum.rpt
report_power > $out/sta_$tag.power.rpt
puts "STA $tag done"
report_design_area
