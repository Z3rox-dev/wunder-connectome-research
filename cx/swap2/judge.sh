#!/bin/bash
# wait for both SW2 runs and compare: main LE8SW2 vs cached LE8T (s700-1000); s2 LE8SW2S vs LE8PCTL (s300-600). Writes logs/cmp_sw2.log, logs/cmp_sw2s.log
cd /workspace/cx; source /venv/main/bin/activate
S2="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15 -p 7774 root@142.115.153.129"
until grep -qxE 'X_SW2_(DONE|FAIL)' logs/queue_lab.out; do sleep 30; done
CX_FASTSCAN=1 python cmp_g.py LE8SW2 LE8T 700 800 900 1000 > logs/cmp_sw2.log 2>&1; echo CMP_SW2_DONE >> logs/cmp_sw2.log
until $S2 'grep -qxE "X_SW2S_(DONE|FAIL)" /workspace/cx/logs/queue_lab.out' 2>/dev/null; do sleep 60; done
$S2 'cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; CX_FASTSCAN=1 python cmp_g.py LE8SW2S LE8PCTL 300 400 500 600' > logs/cmp_sw2s.log 2>&1; echo CMP_SW2S_DONE >> logs/cmp_sw2s.log
