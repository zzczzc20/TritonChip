#!/bin/bash
# adapter_mutants.sh TREE OUTDIR (thor) -- one-change mutants of the FREE_WR logic of rtl/fpga/tnca_line_axi.v; the lockstep inside tb_line_axi (FREE_WR 1 against the delivered build) must fail on every one.
T=$1; O=$2; mkdir -p $O; cd $T || exit 2
source ~/tc_env/env.sh >/dev/null 2>&1
mut() { # name old new
  local name=$1 old=$2 new=$3 res="" cfg w n p l r out
  python3 - "$old" "$new" "$O/m_$name.v" <<'PY'
import sys
old,new,out=sys.argv[1:4]
s=open('rtl/fpga/tnca_line_axi.v').read()
assert s.count(old)==1, ('pattern not unique', old, s.count(old))
open(out,'w').write(s.replace(old,new,1))
PY
  [ $? -eq 0 ] || { echo "MUTANT-SETUP-FAIL $name"; return; }
  for cfg in "512 8 1 1 1" "256 3 0 0 1" "512 8 1 0 0"; do
    set -- $cfg; w=$1; n=$2; p=$3; l=$4; r=$5
    iverilog -g2012 -s tb_line_axi -Ptb_line_axi.DATA_W=$w -Ptb_line_axi.OUT_N=$n -Ptb_line_axi.PIPELINED_ISSUE=$p -Ptb_line_axi.LINE_LUTRAM=$l -Ptb_line_axi.REQ_REG=$r -Ptb_line_axi.FREE_WR=1 -Ptb_line_axi.WRITE_ACK=1 \
      -o $O/m_$name.vvp $O/m_$name.v tb/fpga/tb_line_axi.v rtl/common/tnca_line_link.v rtl/common/tnca_fifo.v > $O/m_$name.build 2>&1 || { res="$res [build fail]"; continue; }
    out=$(timeout 600 vvp $O/m_$name.vvp 2>&1 | grep -E "lockstep|FATAL|PASS|FAIL" | head -1)
    res="$res [$w/$n/$p/$l/$r: $(echo $out | cut -c1-80)]"
  done
  echo "$name:$res"
}
mut wrongslot "for(i=0;i<OUT_N;i=i+1)if(ff_oh[i])begin" "for(i=0;i<OUT_N;i=i+1)if(ff_oh[(i+1)%OUT_N])begin"
mut notag     "source[i]<=in_src;tag[i]<=in_tag;
    end
   end" "source[i]<=in_src;
    end
   end"
mut lutram    "if(FREE_WR ? (rst_n && ff_have) : (rst_n && in_valid && req_ready_i)) wbuf[free_slot]<=in_wdata;" "if(rst_n && in_valid && req_ready_i && 0) wbuf[free_slot]<=in_wdata;"
mut rspdata   "rsp_rdata<=m_rdata;rsp_src<=source[m_rid];rsp_tag<=tag[m_rid];end" "rsp_rdata<=m_rdata;rsp_src<=source[m_rid];rsp_tag<=tag[m_bid];end"
echo ADAPTER_MUTANTS_DONE
