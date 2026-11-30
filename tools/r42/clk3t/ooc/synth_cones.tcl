# synth_cones.tcl SYNTH_DCP OUT -- post-synthesis look at the three transfer-engine cones in a tile netlist (R42 clk3t): the paths into the address-multiplier registers (mul_q / pp_*), into dl_boxel,
# into vw_lane_en from the transposed-write registers, the DSP48E2 cells of u_txf with their register flags, and the logic levels of each. Domain: synthesized netlist, estimated net delays (no placement).
set dcp [lindex $::argv 0]; set o [lindex $::argv 1]
file mkdir $o
open_checkpoint $dcp
proc cells {pat} { return [get_cells -quiet -hier -filter "NAME =~ $pat"] }
report_timing -from [cells *u_txf/mo_c_reg*] -to [cells *u_txf/pp_*_reg*] -max_paths 3 -nworst 1 -unique_pins -path_type full -input_pins -file $o/mul_pp.rpt
report_timing -from [cells *u_txf/t_mp_reg*] -to [cells *u_txf/mul_q_reg*] -max_paths 3 -nworst 1 -unique_pins -path_type full -input_pins -file $o/mul_q.rpt
report_timing -from [cells *u_txf/pp_*_reg*] -to [cells *u_txf/t_acc_reg*] -max_paths 3 -nworst 1 -unique_pins -path_type full -input_pins -file $o/mul_sum.rpt
report_timing -from [concat [cells *u_txf/dl_word_reg*] [cells *u_txf/bf_q_reg*] [cells *u_txf/dl_boxel_reg*]] -to [cells *u_txf/dl_boxel_reg*] -max_paths 3 -nworst 1 -unique_pins -path_type full -input_pins -file $o/boxel.rpt
report_timing -from [concat [cells *u_txf/x_q_reg*] [cells *u_txf/x_held_reg*] [cells *u_txf/t_unit_reg*]] -to [cells *u_txf/vw_lane_en_reg*] -max_paths 3 -nworst 1 -unique_pins -path_type full -input_pins -file $o/xlane.rpt
report_timing -to [cells *u_txf/vw_lane_en_reg*] -max_paths 5 -nworst 1 -unique_pins -file $o/to_vw_lane_en.rpt
set fh [open $o/dsp.txt w]
foreach d [get_cells -quiet -hier -filter {REF_NAME =~ DSP48E2 && NAME =~ *u_txf/*}] {
    puts $fh "[get_property NAME $d] AREG=[get_property AREG $d] BREG=[get_property BREG $d] MREG=[get_property MREG $d] PREG=[get_property PREG $d]"
}
close $fh
puts DONE
