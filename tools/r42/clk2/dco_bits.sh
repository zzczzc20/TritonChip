#!/bin/bash
# dco_bits.sh TREE OUTDIR  (GB10, nice 19, one process) -- tools/r38/dco_bench.py (the DCO benchmark: real TMU register writes through the slices) on the
# 2x2 system at CLKFIX2 = 0 and 3072 (bits 10 + 11), DCO_REGISTER_WRITES 1, DCO_TLW_PIPE_STAGES 2, DRAM interval 8. Prints the per-run cycle lines of both.
R=$1; O=$2; mkdir -p $O; cd $R || exit 2
source ~/tc_env/env.sh >/dev/null 2>&1
PY=$HOME/tc_env/torchenv/bin/python
export PYTHONPATH=$R/python:$R/compiler/python:$R/tools/asm
RTL=$R/rtl
RTLY="-y $RTL/common -y $RTL/core -y $RTL/gen -y $RTL/nuca -y $RTL/noc -y $RTL/tile -y $RTL/fpga -y $RTL -I $RTL/noc"
mkdir -p sim/build
for m in ${DCO_MASKS:-0 3072}; do
  iverilog -g2005 -I $RTL/common $RTLY -P tb_tnca_top.SETS=8 -P tb_tnca_top.SET_W=3 -P tb_tnca_top.WAYS=4 -P tb_tnca_top.WAY_W=2 -P tb_tnca_top.DRAM_LINES=32768 \
     -P tb_tnca_top.DRAM_STALL=0 -P tb_tnca_top.DRAM_OOO=1 -P tb_tnca_top.DRAM_LAT=40 -P tb_tnca_top.DRAM_INTERVAL=8 \
     -P tb_tnca_top.CLKFIX2=$m -P tb_tnca_top.CLKFIX=${DCO_CLKFIX:-0} -P tb_tnca_top.DCO_RW=1 -P tb_tnca_top.DCO_TLWP=2 -o sim/build/tb_top_dco_i8.vvp tb/top/tb_tnca_top.v $RTL/tnca_top.v tb/common/tnca_dram_model.v 2>&1 | grep -v warning | head -3
  nice -n 19 $PY tools/r38/dco_bench.py --dram-interval 8 --only ${DCO_ONLY:-xw} --policies ${DCO_POL:-rr,at} --jobs 1 --json $O/dco_m$m.json > $O/dco_m$m.log 2>&1
  echo "CLKFIX2=$m exit=$?"; tail -12 $O/dco_m$m.log
done
echo DCO_DONE
