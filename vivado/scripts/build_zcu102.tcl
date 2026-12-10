# ZCU102 build: Zynq UltraScale+ PS + snape_axi (rtl/snape_axi.sv) -> bitstream + XSA for PetaLinux.
#   vivado -mode batch -source vivado/scripts/build_zcu102.tcl          (run vivado/scripts/preflight.ps1 first)
# Mapping: weight lanes 0..3 -> S_AXI_HP0..3_FPD (128-bit), control memory -> S_AXI_HPC0_FPD, registers <- M_AXI_HPM0_FPD.
# Spinner: --board <regs>,<img>,<kv> with regs = the s_axil address printed below, img/kv = reserved DDR buffers.
# shortcut: untested on a real Vivado run yet; board_part/IP property names may need adjusting to the installed versions.
set root  [file normalize [file join [file dirname [info script]] .. ..]]
set out   $root/build/vivado
set fclk  [expr {[info exists ::env(SNAPE_MHZ)] ? $::env(SNAPE_MHZ) : 150}]

create_project snape_zcu102 $out -part xczu9eg-ffvb1156-2-e -force
catch {set_property board_part [lindex [get_board_parts -quiet *zcu102*] end] [current_project]}
add_files [glob $root/rtl/*.sv]
set_property file_type SystemVerilog [get_files *.sv]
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
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $fclk] $ps

set sn [create_bd_cell -type module -reference snape_axi snape]
set clk /zynq/pl_clk0
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config [list Clk_master $clk Clk_slave $clk Clk_xbar $clk Master /zynq/M_AXI_HPM0_FPD Slave /snape/s_axil intc_ip New] \
    [get_bd_intf_pins snape/s_axil]
foreach {m s} {m_axi_c S_AXI_HPC0_FPD m_axi_l0 S_AXI_HP0_FPD m_axi_l1 S_AXI_HP1_FPD m_axi_l2 S_AXI_HP2_FPD m_axi_l3 S_AXI_HP3_FPD} {
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
        -config [list Clk_master $clk Clk_slave $clk Clk_xbar $clk Master /snape/$m Slave /zynq/$s intc_ip New] \
        [get_bd_intf_pins zynq/$s]
}
assign_bd_address
validate_bd_design
save_bd_design
puts "SNAPE_REGS [get_property OFFSET [get_bd_addr_segs -of_objects [get_bd_addr_spaces zynq/Data] -filter {NAME =~ *s_axil*}]]"

make_wrapper -files [get_files snape.bd] -top
add_files -norecurse [glob $out/snape_zcu102.gen/sources_1/bd/snape/hdl/snape_wrapper.v]
set_property top snape_wrapper [current_fileset]
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
open_run impl_1
report_utilization -file $out/utilization.rpt
report_timing_summary -file $out/timing.rpt
write_hw_platform -fixed -include_bit -force $out/snape_zcu102.xsa
puts "SNAPE_BUILD_DONE $out/snape_zcu102.xsa"
