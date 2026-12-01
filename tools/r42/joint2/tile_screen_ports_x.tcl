#==============================================================================
# tile_screen_ports.tcl (R42 clk2: tile_screen.tcl with delays on the tile ports, env IN_DELAY / OUT_DELAY in ns, default 2.5) -- out-of-context place and route of one TNCA tile at a chosen period (R42-area, clock study).
# Same flow as flow/fpga/screen_r41_tile.tcl from the cut tile checkpoint (tile_synth.dcp), with the clock period a
# parameter. Optimistic like that screen: no shell, no other tile, no SLR crossing.
#   vivado -mode batch -nojournal -source tile_screen.tcl -tclargs TILE_SYNTH_DCP SLR PERIOD_NS OUT_DIR THREADS
# Writes (no checkpoint other than placed/routed in OUT_DIR): utilization_routed.rpt, timing_routed.rpt, endpoints.csv (every
# endpoint with slack below 1.5 ns: slack, start, end, levels, datapath delay, logic delay, net delay), top_paths_routed.rpt.
#==============================================================================
set dcp    [file normalize [lindex $::argv 0]]
set slr    [lindex $::argv 1]
set period [lindex $::argv 2]
set out    [file normalize [lindex $::argv 3]]
set thr    [lindex $::argv 4]
if {[file exists $out]} {error "output must be fresh: $out"}
file mkdir $out
set_param general.maxThreads $thr
create_project -in_memory -part xcu280-fsvh2892-2L-e
add_files $dcp
link_design -mode out_of_context -part xcu280-fsvh2892-2L-e -top tnca_tile
create_clock -name clk -period $period [get_ports clk]
# R42 clk2: the plain tile screen leaves the ports unconstrained, so a path that continues past the tile boundary is not timed (and not optimised).
# Here every input arrives IN_DELAY ns after the clock edge and every output has OUT_DELAY ns of logic and net after the tile (shell, network interface, mesh FIFO).
set in_d 2.5; set out_d 2.5
if {[info exists ::env(IN_DELAY)]}  {set in_d $::env(IN_DELAY)}
if {[info exists ::env(OUT_DELAY)]} {set out_d $::env(OUT_DELAY)}
set_input_delay  -clock clk $in_d  [get_ports -filter {DIRECTION == IN && NAME != clk}]
set_output_delay -clock clk $out_d [all_outputs]
set pb [create_pblock tile_pb]
resize_pblock $pb -add SLR$slr
add_cells_to_pblock $pb -top
set_property CONTAIN_ROUTING 1 $pb
report_utilization -file $out/utilization_synth.rpt
# R42 joint2: directive knobs (env OPT_DIR, PLACE_DIR, POPT1_DIR, ROUTE_DIR, POPT2_DIR; unset = the plain commands of tile_screen_ports.tcl, PLACE_DIR default SSI_SpreadSLLs)
proc dopt {cmd env} { if {[info exists ::env($env)] && $::env($env) ne ""} { puts "DIRECTIVE $cmd $::env($env)"; return [list -directive $::env($env)] }; return {} }
eval opt_design [dopt opt_design OPT_DIR]
set pd SSI_SpreadSLLs; if {[info exists ::env(PLACE_DIR)] && $::env(PLACE_DIR) ne ""} {set pd $::env(PLACE_DIR)}
place_design -directive $pd
eval phys_opt_design [dopt phys_opt_design POPT1_DIR]
write_checkpoint -force $out/placed.dcp
report_timing_summary -no_detailed_paths -file $out/timing_placed.rpt
eval route_design [dopt route_design ROUTE_DIR]
eval phys_opt_design [dopt phys_opt_design POPT2_DIR]
write_checkpoint -force $out/routed.dcp
report_utilization -file $out/utilization_routed.rpt
report_timing_summary -max_paths 20 -file $out/timing_routed.rpt
report_timing -max_paths 500 -nworst 1 -unique_pins -file $out/top_paths_routed.rpt
set fh [open $out/endpoints.csv w]
puts $fh "slack,start,end,levels,delay,logic,net"
foreach p [get_timing_paths -max_paths 200000 -nworst 1 -unique_pins -slack_lesser_than 1.5 -setup] {
    puts $fh [join [list [get_property SLACK $p] [get_property STARTPOINT_PIN $p] [get_property ENDPOINT_PIN $p] \
        [get_property LOGIC_LEVELS $p] [get_property DATAPATH_DELAY $p] [get_property DATAPATH_LOGIC_DELAY $p] \
        [get_property DATAPATH_NET_DELAY $p]] ","]
}
close $fh
puts DONE
