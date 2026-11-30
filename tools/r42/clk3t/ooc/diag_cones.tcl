# diag_cones.tcl ROUTED_DCP OUT -- worst routed paths of the three transfer-engine cones in a routed tile checkpoint (R42 clk3t), written so that it finds the registers of the shipped
# netlist (t_mp / mul_q, dl_word / dl_boxel, x_q / vw_lane_en) and of the netlist with bits 24-27 (mo_c / mo_s -> pp_* partial products, bf_q, x_lgd_q): the same names serve both runs.
set dcp [lindex $::argv 0]; set o [lindex $::argv 1]
file mkdir $o
open_checkpoint $dcp
proc cells {args} { set r {}; foreach p $args { set r [concat $r [get_cells -quiet -hier -filter "NAME =~ $p"]] }; return $r }
proc rep {name from to} {
    global o
    if {[llength $from] == 0 || [llength $to] == 0} { set fh [open $o/$name.rpt w]; puts $fh "no cells: from [llength $from] to [llength $to]"; close $fh; return }
    report_timing -from $from -to $to -max_paths 3 -nworst 1 -unique_pins -path_type full -input_pins -file $o/$name.rpt
}
rep mul   [cells *u_txf/t_mp_reg* *u_txf/mo_c_reg* *u_txf/mo_s_reg* *u_txf/t_c*_reg* *u_txf/t_s*_reg*] [cells *u_txf/mul_q_reg* *u_txf/pp_ll_reg* *u_txf/pp_lh_reg* *u_txf/pp_hl_reg*]
rep acc   [cells *u_txf/mul_q_reg* *u_txf/pp_ll_reg* *u_txf/pp_lh_reg* *u_txf/pp_hl_reg*] [cells *u_txf/t_acc_reg*]
rep boxel [cells *u_txf/dl_word_reg* *u_txf/dl_buf_reg* *u_txf/bf_q_reg* *u_txf/dl_boxel_reg*] [cells *u_txf/dl_boxel_reg* *u_txf/box_mul*]
rep xlane [cells *u_txf/x_q_reg* *u_txf/x_held_reg* *u_txf/t_unit_reg* *u_txf/t_esz_reg* *u_txf/x_lgd_q_reg* *u_txf/t_b3_reg*] [cells *u_txf/vw_lane_en_reg*]
set fh [open $o/dsp.txt w]
foreach d [get_cells -quiet -hier -filter {REF_NAME =~ DSP48E2 && NAME =~ *u_txf/*}] {
    puts $fh "[get_property NAME $d] AREG=[get_property AREG $d] BREG=[get_property BREG $d] MREG=[get_property MREG $d] PREG=[get_property PREG $d]"
}
close $fh
puts DONE
