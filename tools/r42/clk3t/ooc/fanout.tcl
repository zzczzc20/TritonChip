# fanout.tcl SYNTH_DCP OUT SPEC... -- loads of reset nets in a synthesized netlist (R42 clk3t RSTTREE2 / RSTDATA evidence). SPEC is "net:NAME" (a net or port net, e.g. net:rst_n) or "cell:PATTERN" (the Q net of the
# register cells matching PATTERN, e.g. cell:*r_rst_n_reg). Writes OUT/fanout.txt: for each net the number of loads, the loads by cell type / pin, and by hierarchy (3 levels), then the 25 nets of the netlist
# with the most loads. Domain: synthesized netlist (no placement), hierarchy kept (FLATTEN=none).
set dcp [lindex $::argv 0]; set out [lindex $::argv 1]; set specs [lrange $::argv 2 end]
file mkdir $out
open_checkpoint $dcp
set fh [open $out/fanout.txt w]
proc report_net {fh label net} {
    set pins [get_pins -quiet -leaf -of_objects $net -filter {DIRECTION == IN}]
    set ports [get_ports -quiet -of_objects $net -filter {DIRECTION == OUT}]
    puts $fh "== $label : net $net : [llength $pins] cell-pin loads, [llength $ports] port loads"
    array unset bytype; array unset byhier
    foreach p $pins {
        set c [get_cells -of_objects $p]
        set k "[get_property REF_NAME $c]/[get_property REF_PIN_NAME $p]"
        if {![info exists bytype($k)]} {set bytype($k) 0}; incr bytype($k)
        set hk [join [lrange [split [get_property NAME $c] /] 0 2] /]
        if {![info exists byhier($hk)]} {set byhier($hk) 0}; incr byhier($hk)
    }
    puts $fh "  by cell/pin:"
    foreach k [lsort [array names bytype]] { puts $fh "    $k $bytype($k)" }
    puts $fh "  by hierarchy (3 levels):"
    foreach k [lsort [array names byhier]] { puts $fh "    $k $byhier($k)" }
}
foreach spec $specs {
    lassign [split $spec ":"] kind arg
    if {$kind eq "net"} {
        foreach n [get_nets -quiet -hier $arg] { report_net $fh $spec $n }
    } else {
        foreach c [get_cells -quiet -hier -filter "NAME =~ $arg"] {
            set q [get_nets -quiet -of_objects [get_pins -of_objects $c -filter {REF_PIN_NAME == Q}]]
            if {$q ne ""} { report_net $fh "$spec ($c)" $q }
        }
    }
}
puts $fh "\n== the 25 nets with the most loads"
set nets [get_nets -hier -filter {TYPE == SIGNAL}]
set lst {}
foreach n $nets { lappend lst [list [llength [get_pins -quiet -leaf -of_objects $n -filter {DIRECTION == IN}]] $n] }
foreach e [lrange [lsort -integer -decreasing -index 0 $lst] 0 24] { puts $fh "  [lindex $e 0] [lindex $e 1]" }
close $fh
puts DONE
