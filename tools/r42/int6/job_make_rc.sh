#!/bin/bash
# make compiler on a COPY of the candidate tree (so that the audited tree is not written), exit code recorded. Domain: static.
O=$HOME/r42/int6_out
rm -rf $O/mkcopy; mkdir -p $O/mkcopy; cd $HOME/r42/int6 && tar cf - --exclude=python/tnca/data . | tar xf - -C $O/mkcopy
cd $O/mkcopy; source ~/tc_env/env.sh; export PYTHONPATH=$PWD/python:$PWD/compiler/python:$PWD/tools/asm
nice -n 19 make compiler TORCH_PYTHON=$TORCH_PYTHON TRITON_PYTHON=$TORCH_PYTHON > $O/make_compiler_cand_rc.log 2>&1
echo "cand make compiler rc=$?" > $O/make_rc.txt
cd $HOME/r42/int6_base; rm -rf $O/mkcopy_base; mkdir -p $O/mkcopy_base; tar cf - --exclude=python/tnca/data . | tar xf - -C $O/mkcopy_base
cd $O/mkcopy_base; export PYTHONPATH=$PWD/python:$PWD/compiler/python:$PWD/tools/asm
nice -n 19 make compiler TORCH_PYTHON=$TORCH_PYTHON TRITON_PYTHON=$TORCH_PYTHON > $O/make_compiler_base_rc.log 2>&1
echo "base make compiler rc=$?" >> $O/make_rc.txt
rm -rf $O/mkcopy $O/mkcopy_base
grep -h "compiler-unit" $O/make_compiler_cand_rc.log $O/make_compiler_base_rc.log >> $O/make_rc.txt
