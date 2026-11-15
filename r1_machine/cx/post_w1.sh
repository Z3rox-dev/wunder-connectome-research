#!/bin/bash
# after wave 1: predictions of the new honest students on valid + cell analysis
cd /workspace/cx; ST=logs/fb_status.txt; PY=/venv/main/bin/python
until grep -q '^W1_DONE\|^W1_FAIL' $ST 2>/dev/null; do sleep 20; done
A=""; for n in STW3T_s96 STW3T_s197 STW3Q_s96; do [ -f runs_h/$n.pt ] && A="$A $n=runs_h/$n.pt"; done
OMP_NUM_THREADS=4 TORCH_NT=6 $PY infer_valid.py $A > logs/infer_w1.log 2>&1
OMP_NUM_THREADS=6 $PY an3.py STW3T_s96 STW3T_s197 STW3Q_s96 > logs/an3_w1.log 2>&1
echo "POST_W1_DONE $(date -u +%FT%TZ)" >> $ST
