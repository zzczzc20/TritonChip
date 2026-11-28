#!/bin/bash
# c2_portjob.sh NAME ROUTED_DCP   (x86 host, tree ~/r42_clk2) -- tools/r42/clk2/tile_ports.tcl on a routed tile-screen checkpoint: times the paths to / from the tile ports
# (output delay / input delay 0), which the tile screen leaves unconstrained. Output in $C2OUT/NAME. THREADS env (default 2). Reads the checkpoint only.
set -u
NAME=$1; DCP=$2
source ~/x86_link_env.sh
ROOT=${C2ROOT:-$HOME/r42_clk2}
OUTROOT=${C2OUT:-$HOME/r42_clk2_out}
OUT=$OUTROOT/$NAME
echo "$(date -u +%FT%TZ) start $NAME port timing of $DCP" >> $OUTROOT/run.log
( cd $OUTROOT && nice -n 5 vivado -mode batch -nojournal -log $NAME.vivado.log -source $ROOT/tools/r42/clk2/tile_ports.tcl -tclargs $DCP $OUT ${THREADS:-2} > /dev/null 2>&1 )
echo "$(date -u +%FT%TZ) end $NAME exit $?" >> $OUTROOT/run.log
