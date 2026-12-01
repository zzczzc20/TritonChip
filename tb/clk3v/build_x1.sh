#!/bin/bash
# build_x1.sh OUTDIR -- Verilator build of the tnca_fmax_x1 miter (thor, nice 19); run OUTDIR/obj/Vx1_miter [cycles] [seed]
set -e
OUT=${1:?outdir}; HERE=$(cd $(dirname $0) && pwd); ROOT=$(cd $HERE/../.. && pwd)
source ~/tc_env/env.sh >/dev/null 2>&1 || true
export VERILATOR_ROOT=$HOME/tc_env/root/usr/share/verilator VERILATOR_BIN=../../bin/verilator_bin
VL=$HOME/tc_env/root/usr/bin/verilator
mkdir -p $OUT && cd $OUT
cp $HERE/x1_miter.cpp .
R=$ROOT/rtl/core
nice -n 19 $VL --cc --exe --build -O3 -Wno-fatal -Wno-lint -Wno-style -Wno-PINNOTFOUND -GX1RV=${X1RV:-1} -GX1FV=${X1FV:-0} --public-flat-rw --top-module x1_miter -Mdir obj \
    $HERE/x1_miter.v $R/tnca_fmax_fma.v $R/tnca_fmax_x1.v $R/tnca_fmax_mul.v $R/tnca_fmax_unitp.v $R/tnca_fmax_alignp.v $R/tnca_fmax_add.v $R/tnca_fmax_sel.v \
    $R/tnca_fmax_round.v $R/tnca_lzc81.v x1_miter.cpp -CFLAGS -O2 -j 4 > build.log 2>&1 || { tail -30 build.log; exit 2; }
echo built $OUT/obj/Vx1_miter
