#!/bin/bash
# usage: tiny_mkprobe.sh TREE_NAME [PROFILE]   builds the probed single-core device bench of the tree ~/r42/TREE_NAME into ~/r42/tiny_out/probe/device.vvp
# (as the xfer worker's xf_mkprobe.sh, with tools/r42/tiny/tiny_probe.v). One iverilog run, nice 19.
TREE=$HOME/r42/${1:-tiny}; PROFILE=${2:-core-vrf-sync-v5-x8-g2c4-dp}
cd $TREE || exit 2
source ~/tc_env/env.sh; export PYTHONPATH=$PWD/python:$PWD/compiler/python:$PWD/tools/asm PYTHONDONTWRITEBYTECODE=1
mkdir -p ~/r42/tiny_out/probe
cp $TREE/tools/r42/tiny/tiny_probe.v ~/r42/tiny_out/probe/tiny_probe.v
nice -n 19 $HOME/tc_env/torchenv/bin/python - <<PY
import os, subprocess, shutil
from tnca import device
p='$PROFILE'
out=os.path.expanduser('~/r42/tiny_out/probe')
rtl=device._package_data('rtl'); tb=device._package_data('tb')
open(out+'/tnca_uarch.vh','w').write(device.uarch_header(p))
argv=[shutil.which('iverilog'),'-g2005','-I',os.path.join(rtl,'common'),'-y',os.path.join(rtl,'core'),'-y',os.path.join(rtl,'common'),
      '-y',os.path.join(rtl,'gen'),'-y',os.path.join(tb,'common'),'-y',os.path.join(rtl,'fpga')]+device.bench_params(p)+['-s','tnca_device','-s','tiny_probe','-o',out+'/device.vvp',out+'/tnca_uarch.vh',
      os.path.join(tb,'device','tnca_device.v'),os.path.join(rtl,'tnca_shell.v'),out+'/tiny_probe.v']
open(out+'/cmd.txt','w').write(' '.join(argv))
r=subprocess.run(argv,capture_output=True,text=True); print(r.returncode, r.stdout[-1500:], r.stderr[-1500:])
PY
