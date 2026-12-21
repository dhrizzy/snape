# Quick out-of-context synthesis of the shell (no PS, no block design): RTL errors, utilisation, first timing estimate.
#   vivado -mode batch -source vivado/scripts/synth_check.tcl     (preflight.ps1 first; SNAPE_MHZ = clock, default 150)
set root [file normalize [file join [file dirname [info script]] .. ..]]
set out  $root/build/vivado_synth
set fclk [expr {[info exists ::env(SNAPE_MHZ)] ? $::env(SNAPE_MHZ) : 150}]
file mkdir $out
set f [open $out/clk.xdc w]
puts $f "create_clock -period [format %.3f [expr {1000.0 / $fclk}]] -name clk \[get_ports clk\]"
close $f
read_verilog -sv [glob $root/rtl/*.sv]
read_verilog [list $root/vivado/src/snape_axi_top.v]   ;# [list]: the repo path may contain spaces
read_xdc [list $out/clk.xdc]
synth_design -top snape_axi_top -part xczu9eg-ffvb1156-2-e -mode out_of_context -include_dirs [list $root/rtl]
report_utilization -file $out/utilization.rpt
report_utilization -hierarchical -hierarchical_depth 3 -file $out/utilization_hier.rpt
report_timing_summary -max_paths 10 -file $out/timing.rpt
puts "SNAPE_SYNTH_DONE WNS [get_property SLACK [get_timing_paths -max_paths 1 -setup]] at $fclk MHz"
