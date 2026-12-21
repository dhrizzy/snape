# Per-unit out-of-context synthesis: reg-to-reg timing and size of each block, a few GB of RAM each (the whole design
# at once needs far more). One line per unit in build/vivado_units/summary.txt, full reports next to it.
#   vivado -mode batch -source vivado/scripts/synth_units.tcl [-tclargs unit ...]     (SNAPE_MHZ = target, default 150)
set root  [file normalize [file join [file dirname [info script]] .. ..]]
set out   $root/build/vivado_units
set fclk  [expr {[info exists ::env(SNAPE_MHZ)] ? $::env(SNAPE_MHZ) : 150}]
set units [expr {$argc ? $argv : {fadd_probe fmul_probe fdiv_probe exp_probe stream_lane kv_unit vpu_core snape_core}}]
set_param general.maxThreads 4
file mkdir $out
foreach u $units {
    read_verilog -sv [concat [glob $root/rtl/*.sv] [glob $root/vivado/src/*.sv]]   ;# src: FPGA-only timing probes
    synth_design -top $u -part xczu9eg-ffvb1156-2-e -mode out_of_context -include_dirs [list $root/rtl] -retiming
    create_clock -period [format %.3f [expr {1000.0 / $fclk}]] -name clk [get_ports clk]
    report_utilization -file $out/$u.util.rpt
    report_timing -max_paths 5 -file $out/$u.timing.rpt
    set p [get_timing_paths -max_paths 1 -setup]
    set s [open $out/summary.txt a]
    puts $s [format "%-14s WNS %8.2f ns (fmax ~%4.0f MHz) levels %3s | LUT %6d FF %6d DSP %4d BRAM %4d | %s -> %s" $u \
        [get_property SLACK $p] [expr {1000.0 / (1000.0 / $fclk - [get_property SLACK $p])}] [get_property LOGIC_LEVELS $p] \
        [llength [get_cells -hier -filter {REF_NAME =~ LUT*}]] [llength [get_cells -hier -filter {REF_NAME =~ FD*}]] \
        [llength [get_cells -hier -filter {REF_NAME =~ DSP*}]] [llength [get_cells -hier -filter {REF_NAME =~ RAMB*}]] \
        [get_property STARTPOINT_PIN $p] [get_property ENDPOINT_PIN $p]]
    close $s
    close_design
}
puts "SNAPE_UNITS_DONE"
