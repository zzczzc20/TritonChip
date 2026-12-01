# hook_dryrun.tcl CHECKPOINT CONFIG HOOK OUTPREFIX  -- the name checks of the placement hook (flow/fpga/place_r40_multicore.tcl) on a synthesized kernel checkpoint
# (tools/r42/area/synth_kernel.tcl output, tnca_multicore_hbm_xo as OOC top). The hook looks its cells up as "*/<path>" under the platform's levels, so every cell name gets a "dut/" prefix
# in the hook's own name lists (a copy of the hook is edited for this, the original is not touched). Pblocks and USER_SLL_REG are set in the in-memory design only; nothing is written back.
# Lesson of link 1b (2026-11-30): the hook is an interface of the RTL and failed after hours of synthesis because a generate block renamed u_r. Domain: synthesized netlist, not the v++ link's netlist.
set dcp [lindex $argv 0]; set cfg [lindex $argv 1]; set hook [lindex $argv 2]; set out [lindex $argv 3]
open_checkpoint $dcp
source $cfg
set fh [open $hook r]; set txt [read $fh]; close $fh
set a {set r40_hier_names [get_property NAME $r40_hier_cells]}
set b {set r40_hier_names [list]; foreach n [get_property NAME $r40_hier_cells] {lappend r40_hier_names "dut/$n"}}
set c {set r40_leaf_names [get_property NAME $r40_leaf_cells]}
set d {set r40_leaf_names [list]; foreach n [get_property NAME $r40_leaf_cells] {lappend r40_leaf_names "dut/$n"}}
foreach {x y} [list $a $b $c $d] {
    set i [string first $x $txt]; if {$i < 0} {puts "HOOK_DRYRUN_FAIL pattern not found: $x"; exit 2}
    set txt [string replace $txt $i [expr {$i + [string length $x] - 1}] $y]
}
# every miss is reported instead of the first one aborting the run: the hook's error calls become dr_miss calls (the hook itself is not touched), and an empty pblock assignment is skipped
set dr_n 0
proc dr_miss {msg} {global dr_n; incr dr_n; puts "HOOK_DRYRUN_MISS $msg"}
set txt [string map [list {error "R40} {dr_miss "R40}] $txt]
set txt [string map [list "proc r40_assign \{cells slr\} \{" "proc r40_assign \{cells slr\} \{\n    if \{\[llength \$cells\] == 0\} \{return\}"] $txt]
set tmp $out.hook.tcl
set fh [open $tmp w]; puts $fh $txt; close $fh
if {[catch {source $tmp} err]} { puts "HOOK_DRYRUN_FAIL $err"; set fh [open $out.result w]; puts $fh "FAIL $err"; close $fh; exit 1 }
set fh [open $out.result w]
if {$dr_n == 0} {puts $fh "OK"; puts "HOOK_DRYRUN_OK"} else {puts $fh "FAIL $dr_n misses (see HOOK_DRYRUN_MISS in the log)"; puts "HOOK_DRYRUN_FAIL $dr_n misses"}
close $fh
