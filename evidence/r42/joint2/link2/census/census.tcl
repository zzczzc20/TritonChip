# link2 (135 MHz, aggressive directives) census: per-endpoint worst setup paths with slack < 2.5 ns on the routed full-device checkpoint
set d /home/vivado/r42link2/link2_135_aggr/xo/tmp/link/vivado/vpl/prj/prj.runs/impl_1/level0_wrapper_routed.dcp
set o /home/vivado/r42link2/link2_135_aggr/census
file mkdir $o
open_checkpoint $d
catch {report_clock_interaction -file $o/clock_interaction.rpt}
catch {report_timing_summary -delay_type max -max_paths 10 -file $o/tsum.rpt}
set paths [get_timing_paths -setup -max_paths 250000 -nworst 1 -slack_lesser_than 2.5]
puts "CENSUS_PATHS [llength $paths]"
proc gp {p n} { if {[catch {set v [get_property $n $p]}]} {return NA}; return $v }
set fh [open $o/paths.csv w]
puts $fh "slack,req,dpd,logic,net,levels,sclk,eclk,start,end"
foreach p $paths {
  puts $fh "[gp $p SLACK],[gp $p REQUIREMENT],[gp $p DATAPATH_DELAY],[gp $p DATAPATH_LOGIC_DELAY],[gp $p DATAPATH_NET_DELAY],[gp $p LOGIC_LEVELS],[gp $p STARTPOINT_CLOCK],[gp $p ENDPOINT_CLOCK],[gp $p STARTPOINT_PIN],[gp $p ENDPOINT_PIN]"
}
close $fh
puts CENSUS_DONE
