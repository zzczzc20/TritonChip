# scgen.tcl: one SmartConnect as the link builds it for a memory outlet (512-bit AXI4 at the kernel clock in,
# 256-bit AXI3 at the HBM clock out), with chosen interface properties of the kernel's master:
#   vivado -mode batch -source scgen.tcl -tclargs NAME NUM_READ_OUTSTANDING NUM_READ_THREADS [ID width of the HBM side, default none]
# Writes NAME/NAME_netlist.v (functional netlist, every module prefixed NAME_, top NAME_top) and NAME/ports.txt.
lassign $argv name outstanding threads mid
create_project -force $name ./$name/prj -part xcu280-fsvh2892-2L-e
create_bd_design sc
set sc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 sc0]
set_property -dict [list CONFIG.NUM_SI 1 CONFIG.NUM_CLKS 2 \
  CONFIG.ADVANCED_PROPERTIES {__view__ {functional {S00_Entry {SUPPORTS_WRAP 0}} timing {S00_Entry {MMU_REGSLICE 1} M00_Exit {REGSLICE 1}}}}] $sc
create_bd_port -dir I -type clk -freq_hz 100000000 aclk
create_bd_port -dir I -type clk -freq_hz 450000000 aclk1
create_bd_port -dir I -type rst aresetn
set s [create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:aximm_rtl:1.0 S00_AXI]
set_property -dict [list CONFIG.PROTOCOL AXI4 CONFIG.ADDR_WIDTH 64 CONFIG.DATA_WIDTH 512 CONFIG.ID_WIDTH 5 \
  CONFIG.NUM_READ_OUTSTANDING $outstanding CONFIG.NUM_WRITE_OUTSTANDING $outstanding \
  CONFIG.NUM_READ_THREADS $threads CONFIG.NUM_WRITE_THREADS $threads \
  CONFIG.MAX_BURST_LENGTH 256 CONFIG.SUPPORTS_NARROW_BURST 1 CONFIG.HAS_BURST 1 CONFIG.HAS_LOCK 0 CONFIG.HAS_CACHE 0 \
  CONFIG.HAS_PROT 0 CONFIG.HAS_QOS 0 CONFIG.HAS_REGION 0 CONFIG.FREQ_HZ 100000000] $s
set m [create_bd_intf_port -mode Master -vlnv xilinx.com:interface:aximm_rtl:1.0 M00_AXI]
set_property -dict [list CONFIG.PROTOCOL AXI3 CONFIG.ADDR_WIDTH 33 CONFIG.DATA_WIDTH 256 CONFIG.FREQ_HZ 450000000] $m
if {$mid ne ""} { set_property CONFIG.ID_WIDTH $mid $m }
connect_bd_net [get_bd_ports aclk] [get_bd_pins sc0/aclk]
connect_bd_net [get_bd_ports aclk1] [get_bd_pins sc0/aclk1]
connect_bd_net [get_bd_ports aresetn] [get_bd_pins sc0/aresetn]
connect_bd_intf_net $s [get_bd_intf_pins sc0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins sc0/M00_AXI] $m
set_property CONFIG.ASSOCIATED_BUSIF S00_AXI [get_bd_ports aclk]
set_property CONFIG.ASSOCIATED_BUSIF M00_AXI [get_bd_ports aclk1]
assign_bd_address
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces S00_AXI]] {
  set_property offset 0x0 $seg
  set_property range 8G $seg
}
validate_bd_design
save_bd_design
set fh [open ./$name/ports.txt w]
foreach i {S00_AXI M00_AXI} {
  puts $fh "$i [get_property CONFIG.NUM_READ_OUTSTANDING [get_bd_intf_pins sc0/$i]] threads [get_property CONFIG.NUM_READ_THREADS [get_bd_intf_pins sc0/$i]] id [get_property CONFIG.ID_WIDTH [get_bd_intf_pins sc0/$i]]"
}
close $fh
set_property synth_checkpoint_mode None [get_files sc.bd]
generate_target all [get_files sc.bd]
add_files -norecurse [make_wrapper -files [get_files sc.bd] -top]
update_compile_order -fileset sources_1
synth_design -top sc_wrapper -part xcu280-fsvh2892-2L-e -mode out_of_context
write_verilog -force -mode funcsim -prefix ${name}_ -rename_top ${name}_top ./$name/${name}_netlist.v
set fh [open ./$name/ports.txt a]
foreach p [lsort [get_ports -filter {NAME =~ M00_AXI_arid* || NAME =~ M00_AXI_rid*}]] { puts $fh "port $p" }
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces S00_AXI]] { puts $fh "segment [get_property offset $seg] [get_property range $seg]" }
close $fh
