# ZCU102 build: Zynq UltraScale+ PS + snape_axi (rtl/snape_axi.sv through vivado/src/snape_axi_top.v) -> bitstream + XSA.
#   vivado -mode batch -source vivado/scripts/build_zcu102.tcl      (preflight.ps1 first; SNAPE_MHZ = PL clock, default 150)
# Mapping: weight lanes 0..3 -> S_AXI_HP0..3_FPD (128-bit), control memory -> S_AXI_HPC0_FPD, registers <- M_AXI_HPM0_FPD.
# Spinner: --board <regs>,<img>,<kv> with regs = the snape s_axil segment printed below (SNAPE_SEG), img/kv = reserved DDR.
set root  [file normalize [file join [file dirname [info script]] .. ..]]
set out   $root/build/vivado
set fclk  [expr {[info exists ::env(SNAPE_MHZ)] ? $::env(SNAPE_MHZ) : 150}]

create_project snape_zcu102 $out -part xczu9eg-ffvb1156-2-e -force
set bp [lindex [lsort [get_board_parts -quiet *zcu102*]] end]
if {$bp eq ""} { error "ZCU102 board files not found: the PS preset (DDR, MIO) comes from them" }
set_property board_part $bp [current_project]
add_files [concat [glob $root/rtl/*.sv] [list $root/vivado/src/snape_axi_top.v]]   ;# lists: the path may contain spaces
set_property file_type SystemVerilog [get_files *.sv]
set_property include_dirs [list $root/rtl] [current_fileset]
update_compile_order -fileset sources_1

create_bd_design snape
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset 1} $ps
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0 1 CONFIG.PSU__USE__M_AXI_GP1 0 CONFIG.PSU__USE__M_AXI_GP2 0 \
    CONFIG.PSU__USE__S_AXI_GP0 1 CONFIG.PSU__SAXIGP0__DATA_WIDTH 128 \
    CONFIG.PSU__USE__S_AXI_GP2 1 CONFIG.PSU__SAXIGP2__DATA_WIDTH 128 \
    CONFIG.PSU__USE__S_AXI_GP3 1 CONFIG.PSU__SAXIGP3__DATA_WIDTH 128 \
    CONFIG.PSU__USE__S_AXI_GP4 1 CONFIG.PSU__SAXIGP4__DATA_WIDTH 128 \
    CONFIG.PSU__USE__S_AXI_GP5 1 CONFIG.PSU__SAXIGP5__DATA_WIDTH 128 \
    CONFIG.PSU__FPGA_PL0_ENABLE 1 CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $fclk] $ps

create_bd_cell -type module -reference snape_axi_top snape
set auto {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} ddr_seg {Auto} intc_ip {New AXI SmartConnect} master_apm {0}}
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config [concat $auto [list Master /zynq/M_AXI_HPM0_FPD Slave /snape/s_axil]] [get_bd_intf_pins snape/s_axil]
foreach {m s} {m_axi_c S_AXI_HPC0_FPD m_axi_l0 S_AXI_HP0_FPD m_axi_l1 S_AXI_HP1_FPD m_axi_l2 S_AXI_HP2_FPD m_axi_l3 S_AXI_HP3_FPD} {
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
        -config [concat $auto [list Master /snape/$m Slave /zynq/$s]] [get_bd_intf_pins zynq/$s]
}
# automation normally wires these through the associated clock/reset; make sure nothing is left floating
if {![llength [get_bd_nets -quiet -of_objects [get_bd_pins snape/clk]]]} { connect_bd_net [get_bd_pins zynq/pl_clk0] [get_bd_pins snape/clk] }
if {![llength [get_bd_nets -quiet -of_objects [get_bd_pins snape/rst_n]]]} {
    connect_bd_net [lindex [get_bd_pins -of_objects [get_bd_cells -filter {VLNV =~ *proc_sys_reset*}] -filter {NAME == peripheral_aresetn}] 0] \
        [get_bd_pins snape/rst_n]
}
assign_bd_address
validate_bd_design
save_bd_design
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces zynq/Data]] {
    puts "SNAPE_SEG [get_property NAME $seg] [get_property OFFSET $seg] [get_property RANGE $seg]"
}

make_wrapper -files [get_files snape.bd] -top
add_files -norecurse [glob $out/snape_zcu102.gen/sources_1/bd/snape/hdl/snape_wrapper.v]
set_property top snape_wrapper [current_fileset]
update_compile_order -fileset sources_1
launch_runs impl_1 -to_step write_bitstream -jobs 2
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "impl_1 did not finish: see $out/snape_zcu102.runs" }
open_run impl_1
report_utilization -file $out/utilization.rpt
report_utilization -hierarchical -hierarchical_depth 3 -file $out/utilization_hier.rpt
report_timing_summary -max_paths 10 -file $out/timing.rpt
write_hw_platform -fixed -include_bit -force $out/snape_zcu102.xsa
puts "SNAPE_BUILD_DONE $out/snape_zcu102.xsa WNS [get_property SLACK [get_timing_paths -max_paths 1 -setup]]"
