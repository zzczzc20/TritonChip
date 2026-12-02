# R42 board4: read-only post-route analysis of a routed image checkpoint at the clock it was routed for.
#   vivado -mode batch -nojournal -log OUT.log -source board4_analyze.tcl -tclargs ROUTED_DCP FRESH_OUT REQUESTED_MHZ
#
# Derived from tools/r41/run2_postlink/analyze_run2.tcl (the script that produced the run-3 raw reports): the same
# report commands with the same options, the same all-groups failing-endpoint census, the same placement audit
# (flow/fpga/audit_r40_placed_cores.tcl on the open checkpoint) and the same platform IRQ trace, cut after the
# essential reports (the long design-analysis diagnostics are not needed for the clock qualification).
# Unlike flow/fpga/audit_r40_operating_clock.tcl it does NOT redefine any clock: that script re-analyses a 100 MHz
# routed checkpoint at a lower hypothetical clock (it refuses a requested frequency above 100 MHz and any original
# period other than 10 ns). The link-2 image was routed for 135 MHz, so this script analyses the routed netlist at
# its own constraints and only asserts that the kernel clock period equals the requested one (identity guard).
# Never writes a checkpoint, never touches a board.
lassign $argv checkpoint out mhz
if {[llength $argv] != 3} {error "expected ROUTED_DCP FRESH_OUT REQUESTED_MHZ"}
if {![string is integer -strict $mhz] || $mhz < 1 || $mhz > 500} {error "requested MHz must be an integer"}
if {![file isfile $checkpoint] || [file exists $out]} {error "existing checkpoint and fresh output required"}
file mkdir $out
set_param general.maxThreads 6
open_checkpoint $checkpoint
proc stamp {m} {puts "R42BOARD4 [clock format [clock seconds] -gmt 1 -format %H:%M:%S] $m"}
stamp opened
set clock_name clk_kernel_00_unbuffered_net
set kernel [get_clocks -quiet $clock_name]
if {[llength $kernel] != 1} {error "expected exactly one $clock_name"}
set period [get_property PERIOD $kernel]
set expected_period [expr {1000.0/$mhz}]
# Vivado exposes PERIOD rounded to 0.001 ns: compare within half that quantum (identity guard, not a slack tolerance).
set tolerance 0.00051
puts "R42_CLOCK_PERIOD_CHECK actual_ns=$period expected_ns=$expected_period tolerance_ns=$tolerance"
if {abs($period-$expected_period) > $tolerance} {
    error "kernel clock period $period ns is not the requested ${mhz} MHz ($expected_period ns)"
}
set hbm [get_clocks -quiet hbm_aclk]
set hbm_period [expr {[llength $hbm] == 1 ? [get_property PERIOD $hbm] : "none"}]
report_clocks -file $out/clocks.rpt
report_route_status -file $out/route_status.rpt
report_timing_summary -delay_type min_max -max_paths 20 -file $out/timing.rpt
stamp timing
report_cdc -details -file $out/cdc.rpt
stamp cdc
report_bus_skew -file $out/bus_skew.rpt
stamp bus_skew
proc slr_of_pin {pin} {
    set cell [get_cells -quiet -of_objects [get_pins -quiet $pin]]
    if {[llength $cell] != 1} {return "?"}
    set slr [get_slrs -quiet -of_objects $cell]
    if {[llength $slr] != 1} {return "?"}
    return [get_property NAME $slr]
}
proc dump {paths file} {
    set f [open $file {WRONLY CREAT EXCL}]
    puts $f "slack_ns\tstartpoint\tendpoint\tlogic_levels\tdatapath_ns\tlogic_ns\tnet_ns\tskew_ns\tstart_slr\tend_slr\tgroup"
    set tns 0.0
    foreach p $paths {
        set s [get_property SLACK $p]
        if {$s < 0} {set tns [expr {$tns + $s}]}
        set sp [get_property STARTPOINT_PIN $p]; set ep [get_property ENDPOINT_PIN $p]
        puts $f [join [list $s $sp $ep [get_property LOGIC_LEVELS $p] [get_property DATAPATH_DELAY $p] \
            [get_property DATAPATH_LOGIC_DELAY $p] [get_property DATAPATH_NET_DELAY $p] \
            [get_property SKEW $p] [slr_of_pin $sp] [slr_of_pin $ep] [get_property GROUP $p]] \t]
    }
    close $f
    return $tns
}
# All path groups, failing setup and hold (shell, platform, inter-clock).
set fs [get_timing_paths -setup -max_paths 20000 -nworst 1 -unique_pins -slack_lesser_than 0]
dump $fs $out/failing_setup_all_groups.tsv
set fh [get_timing_paths -hold -max_paths 20000 -nworst 1 -unique_pins -slack_lesser_than 0]
dump $fh $out/failing_hold_all_groups.tsv
stamp "all-groups setup=[llength $fs] hold=[llength $fh]"
# Three-core SLR audit on the open routed checkpoint.
set root [file normalize [file join [file dirname [info script]] ../..]]
set placement_audit [file join $root flow fpga audit_r40_placed_cores.tcl]
if {![file isfile $placement_audit]} {error "placement audit script missing: $placement_audit"}
set ::r40_shared_checkpoint [file normalize $checkpoint]
set argv [list $checkpoint [file join $out actual_cores.rpt]]
source $placement_audit
unset ::r40_shared_checkpoint
stamp "actual core placement verified"
set irq_trace_script [file join $root tools r41 run2_postlink trace_platform_irq.tcl]
if {[file isfile $irq_trace_script]} {
    if {[catch {source $irq_trace_script} msg]} {puts "WARN platform IRQ trace $msg"} else {stamp "platform IRQ trace recorded"}
}
set f [open [file join $out analysis.tsv] {WRONLY CREAT EXCL}]
puts $f "checkpoint\t$checkpoint"
puts $f "requested_mhz\t$mhz"
puts $f "kernel_clock\t$clock_name"
puts $f "kernel_period_ns\t$period"
puts $f "expected_period_ns\t$expected_period"
puts $f "hbm_aclk_period_ns\t$hbm_period"
puts $f "scope\tunchanged routed netlist at its own constraints (no clock redefinition); no board qualification"
close $f
set early [open [file join $out essential.ready] {WRONLY CREAT EXCL}]
puts $early "raw route, timing, CDC, bus skew, setup census and placement reports closed"
close $early
stamp "essential reports ready for review"
report_utilization -slr -file $out/utilization_slr.rpt
report_clock_interaction -delay_type min_max -file $out/clock_interaction.rpt
check_timing -verbose -file $out/checks.rpt
stamp done
puts "R42BOARD4_ANALYSIS_DONE"
exit
