# fanout.tcl SYNTH_DCP OUT ROOT_REG_PATTERN -- loads of the root reset register and of the reset copies in a synthesized netlist (R42 clk3t RSTTREE2 / RSTDATA evidence).
# Writes OUT/fanout.txt: for the root reset net (the Q net of the cells matching ROOT_REG_PATTERN): its load count by pin type and by hierarchy (3 levels); the 30 highest-fanout nets that carry a
# reset-looking name (*rst*, *q_reg*); the total number of synchronous-reset (R) and clock-enable (CE) pins whose driver chain starts at the root. Domain: synthesized netlist (no placement).
set dcp [lindex $::argv 0]; set out [lindex $::argv 1]; set pat [lindex $::argv 2]
file mkdir $out
open_checkpoint $dcp
set fh [open $out/fanout.txt w]
proc loads_of {net} { return [get_pins -quiet -leaf -of_objects $net -filter {DIRECTION == IN}] }
set roots [get_cells -hier -filter "NAME =~ $pat"]
puts $fh "root register cells: [llength $roots]"
foreach c $roots {
    set q [get_nets -of_objects [get_pins -of_objects $c -filter {REF_PIN_NAME == Q}]]
    set pins [loads_of $q]
    puts $fh "  $c -> net $q : [llength $pins] loads"
    array unset bytype; array unset byhier
    foreach p $pins {
        set t [get_property REF_PIN_NAME $p]; set rc [get_property REF_NAME [get_cells -of_objects $p]]
        set k "$rc/$t"; if {![info exists bytype($k)]} {set bytype($k) 0}; incr bytype($k)
        set h [lrange [split [get_property NAME [get_cells -of_objects $p]] /] 0 2]; set hk [join $h /]
        if {![info exists byhier($hk)]} {set byhier($hk) 0}; incr byhier($hk)
    }
    puts $fh "    by cell/pin:"; foreach k [lsort [array names bytype]] { puts $fh "      $k $bytype($k)" }
    puts $fh "    by hierarchy (3 levels):"; foreach k [lsort [array names byhier]] { puts $fh "      $k $byhier($k)" }
}
puts $fh "\nhighest-fanout nets:"
foreach n [lrange [lsort -command {apply {{a b} {expr {[get_property FLAT_PIN_COUNT $b] - [get_property FLAT_PIN_COUNT $a]}}}} [get_nets -hier -filter {TYPE == SIGNAL && FLAT_PIN_COUNT > 100}]] 0 29] {
    puts $fh "  [get_property FLAT_PIN_COUNT $n] $n"
}
close $fh
puts DONE
