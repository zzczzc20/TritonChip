#!/bin/bash
# make_ref.sh TREE [COMMIT=955e0666]  -- writes TREE/sim_ref_tmp/tnca_tensor_ref.v: the base commit's transfer engine with the module renamed (the reference of tb_txf_clk3t / txf_lock.sh / txf_mutants.sh)
T=$1; C=${2:-955e0666}
mkdir -p $T/sim_ref_tmp
( cd $T && git show $C:rtl/core/tnca_tensor.v | sed 's/^module tnca_tensor #(/module tnca_tensor_ref #(/' > sim_ref_tmp/tnca_tensor_ref.v )
grep -c "^module tnca_tensor_ref" $T/sim_ref_tmp/tnca_tensor_ref.v
