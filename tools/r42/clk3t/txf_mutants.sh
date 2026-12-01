#!/bin/bash
# txf_mutants.sh TREE OUTDIR  (thor) -- one-change mutants of the three TXF bits of rtl/core/tnca_tensor.v; the lockstep bench tb_txf_clk3t (TXF=15) must FAIL on every one.
T=$1; O=$2; mkdir -p $O; cd $T || exit 2
source ~/tc_env/env.sh >/dev/null 2>&1
mut() { # name old new
  local name=$1
  python3 - "$2" "$3" "$O/m_$1.v" <<'PY'
import sys
old,new,out=sys.argv[1:4]
s=open('rtl/core/tnca_tensor.v').read()
assert s.count(old)==1, ('pattern not unique', old, s.count(old))
open(out,'w').write(s.replace(old,new,1))
PY
  [ $? -eq 0 ] || { echo "MUTANT-SETUP-FAIL $1"; return; }
  res=""
  for LN in 0 1; do for SD in 1 2; do
    iverilog -g2012 -Irtl/common -s tb_txf_clk3t -Ptb_txf_clk3t.LINE=$LN -Ptb_txf_clk3t.TXF=15 -Ptb_txf_clk3t.SEED=$SD -Ptb_txf_clk3t.NCMD=300 -o $O/m_${name}_${LN}$SD.vvp tb/core/tb_txf_clk3t.v $O/m_$name.v sim_ref_tmp/tnca_tensor_ref.v > $O/m_${name}_${LN}$SD.build 2>&1 || { echo "MUTANT-BUILD-FAIL $name"; return; }
    out=$(nice -n 19 timeout 1800 vvp $O/m_${name}_${LN}$SD.vvp 2>&1 | grep -E "TXF LOCK PASS|LOCK:|FATAL|differ|timeout" | head -1)
    case "$out" in *"TXF LOCK PASS"*) res="$res [line=$LN seed=$SD survived]";; *) res="$res [line=$LN seed=$SD killed: $(echo $out | cut -c1-70)]"; break 2;; esac
    rm -f $O/m_${name}_${LN}$SD.vvp
  done; done
  case "$res" in *killed*) echo "KILLED $1:$res";; *) echo "SURVIVED $1 (the bench missed it):$res";; esac
}
mut lanemask      "x_lmask_q <= (x_b ? (t_b3[4] ? 4'b1100 : t_b3[3] ? 4'b1110 : 4'b1111)" "x_lmask_q <= (x_b ? (t_b3[4] ? 4'b1100 : t_b3[3] ? 4'b1100 : 4'b1111)"
mut lgd           "x_lgd_q   <= (x_b ? 3'd0 : 3'd1) +" "x_lgd_q   <= (x_b ? 3'd1 : 3'd1) +"
mut idxwidth      "wire [11:0] x_idx   = x_b ? {t_unit[8:0], x_qe[2:0]}" "wire [11:0] x_idx   = x_b ? {t_unit[8:0], x_qe[1:0], 1'b0}"
mut vreg          "(t_wbase + x_dd[11:4]) : (t_wbase + x_ddst_m[13:6])" "(t_wbase + x_dd[10:3]) : (t_wbase + x_ddst_m[13:6])"
mut boxf9         "x = p * f[8:0];" "x = p * f[7:0];"
mut boxsat        "if (f[20])                box_mul2 = (p != 21'd0) ? 21'h100000 : 21'd0;" "if (f[20])                box_mul2 = 21'h100000;"
mut boxsel        "bf_q  <= box_factor(ldf_q ? (dl_word[2:0] + 3'd1)" "bf_q  <= box_factor(ldf_q ? (dl_word[2:0] + 3'd0)"
mut boxsel2       ": (dl_word[2:0] - 3'd6));" ": (dl_word[2:0] - 3'd5));"
mut splithl       "wire [63:0] mul_qe = MSPLIT ? (pp_ll + {(pp_lh + pp_hl), 32'd0}) : mul_q;" "wire [63:0] mul_qe = MSPLIT ? (pp_ll + {pp_lh, 32'd0}) : mul_q;"
mut splitlh       "wire [63:0] mul_qe = MSPLIT ? (pp_ll + {(pp_lh + pp_hl), 32'd0}) : mul_q;" "wire [63:0] mul_qe = MSPLIT ? (pp_ll + {pp_hl, 32'd0}) : mul_q;"
mut splitll       "pp_ll <= mo_c[31:0] * mo_s[31:0];" "pp_ll <= mo_c[30:0] * mo_s[31:0];"
mut mpsinit       "(d_rank[t_desc] == 8'd4) ? 4'b0010" "(d_rank[t_desc] == 8'd2) ? 4'b0010"
mut mpsstep       "mps_q <= mps_q[3] ? mps_q : (mps_q << 1);" "mps_q <= mps_q;"
mut ldfq          "ldf_q <= (st == S_LDWAIT) || (st == S_LDFOLD);" "ldf_q <= (st == S_LDFOLD);"
echo MUTANTS_DONE
