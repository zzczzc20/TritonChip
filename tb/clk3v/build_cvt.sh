#!/bin/bash
# build_cvt.sh OUTDIR -- Verilator build of the tnca_cvt2b_xls miter (thor, nice 19); run OUTDIR/obj/Vcvt_miter [random words]
set -e
OUT=${1:?outdir}; HERE=$(cd $(dirname $0) && pwd); ROOT=$(cd $HERE/../.. && pwd)
export VERILATOR_ROOT=$HOME/tc_env/root/usr/share/verilator VERILATOR_BIN=../../bin/verilator_bin
VL=$HOME/tc_env/root/usr/bin/verilator
mkdir -p $OUT && cd $OUT
cp $HERE/cvt_miter.cpp .
nice -n 19 $VL --cc --exe --build -O2 -Wno-fatal -Wno-lint -Wno-style --top-module cvt_miter -Mdir obj \
    $HERE/cvt_miter.v $ROOT/rtl/gen/tnca_cvt2b_xls.v $ROOT/rtl/gen/tnca_cvt_comb_xls.v cvt_miter.cpp -CFLAGS -O1 -j 4 > build.log 2>&1 || { tail -30 build.log; exit 2; }
echo built $OUT/obj/Vcvt_miter
