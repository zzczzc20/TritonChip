#!/bin/bash
# waits for both audits, then compare + summary. Domain: compile-only / static (reads reports).
O=$HOME/r42/int6_out
while kill -0 $(cat $O/audit_cand/audit.pid) 2>/dev/null || kill -0 $(cat $O/audit_base/audit.pid) 2>/dev/null; do sleep 20; done
cd $HOME/r42/int6; source ~/tc_env/env.sh; export PYTHONPATH=$PWD/python:$PWD/compiler/python:$PWD/tools/asm
PY=$HOME/tc_env/torchenv/bin/python
nice -n 19 $PY tools/r42/int5/audit145.py compare --control $O/audit_base/report.json --candidate $O/audit_cand/report.json \
  --out $O/audit_compare.json --table $O/audit_table.md > $O/audit_compare.txt 2>&1
nice -n 19 $PY tools/r42/int6/audit_summary.py $O/audit_base/report.json $O/audit_cand/report.json $O/audit_compare.json $O/audit >> $O/audit_compare.txt 2>&1
echo "compare rc=$?" >> $O/audit_compare.txt
