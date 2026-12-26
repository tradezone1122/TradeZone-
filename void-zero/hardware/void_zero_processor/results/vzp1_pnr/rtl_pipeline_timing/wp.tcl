set plat $::env(PLAT); set here $::env(PHYS)
read_lef $plat/sg13g2_tech.lef; read_lef $plat/sg13g2_stdcell.lef; foreach l [glob $plat/RM_IHPSG13_1P_*.lef] { read_lef $l }
read_liberty $plat/sg13g2_stdcell_typ_1p20V_25C.lib; foreach l [glob $plat/RM_IHPSG13_1P_*_typ_1p20V_25C.lib] { read_liberty $l }
read_db $::env(ODB); read_sdc $here/vzp1.sdc; source $plat/setRC.tcl
set_propagated_clock [all_clocks]
estimate_parasitics -placement
report_checks -path_delay max -path_group clk -group_count 1 -format full_clock_expanded -fields {fanout} -digits 3 > worst.rpt
report_checks -path_delay max -path_group clk -group_count 300 -endpoint_count 1 -format end > ends.rpt
report_wns; report_tns
