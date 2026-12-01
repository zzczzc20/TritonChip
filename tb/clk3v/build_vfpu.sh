#!/bin/bash
# build_vfpu.sh OUTDIR -- Verilator build of the tnca_vector_fpu miter (thor, nice 19); run OUTDIR/obj/Vvfpu_miter [cycles] [seed]
set -e
OUT=${1:?outdir}; HERE=$(cd $(dirname $0) && pwd); ROOT=$(cd $HERE/../.. && pwd)
export VERILATOR_ROOT=$HOME/tc_env/root/usr/share/verilator VERILATOR_BIN=../../bin/verilator_bin
VL=$HOME/tc_env/root/usr/bin/verilator
mkdir -p $OUT && cd $OUT
cp $HERE/vfpu_miter.cpp .
nice -n 19 $VL --cc --exe --build -O3 -Wno-fatal -Wno-lint -Wno-style -Wno-PINNOTFOUND -GX1RV=${X1RV:-1} -GCVTBV=${CVTBV:-1} -Wno-MULTIDRIVEN --top-module vfpu_miter -Mdir obj -I$ROOT/rtl/common -y $ROOT/rtl/core -y $ROOT/rtl/gen -y $ROOT/rtl/common \
    $HERE/vfpu_miter.v vfpu_miter.cpp -CFLAGS -O2 -j 4 > build.log 2>&1 || { tail -30 build.log; exit 2; }
echo built $OUT/obj/Vvfpu_miter
