#!/bin/bash
# 11-11 (s2, detached): honest student judge of the mirror-DOMAIN flag in the STUDENTS.  STQC_s96/197/300 = students mirrored on ALL regimes with --mcond 1 (training-only flag, identity at inference -> same kernel), teacher TQU;
# compared with STQU (same teacher, students without the mirror) and with the controls STQ0.  Without the flag the student mirror cost r0 -.0014 ... -.0041 (STQM/STQR/STQN).  -> logs/stqc_eval.log, markers logs/stqc.status
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1 CX_QTD=1; PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/stqc.status; echo "START $(date -u +%H:%M)" >> $ST
[ -s /dev/shm/train_tchTQU.npy ] || { echo "TQU_MISSING" >> $ST; exit 1; }
K="--hid 192 --layers 2 --cell mingru-H192 --epochs 14 --bs 16 --nb 15 --chunk 1000 --lr 1e-3 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --addvalid v1 --vrep 3 --evals 2 --unmix 1 --hier 128 --sside 48 --kdreg 0.5,0.5,0.5,2 --dist 1.0 --fast 1 --graph 1 --compile 1 --mirror exact --pmirror 0.5 --mcond 1"
run() { $PY train.py --name $1 $K --teacher /dev/shm/train_tchTQU.npy --seed $2 > logs/$1.log 2>&1 || $PY train.py --name $1 $K --teacher /dev/shm/train_tchTQU.npy --seed $2 > logs/$1.log 2>&1; echo "$1 $(date -u +%H:%M)" >> $ST; }
run STQC_s96 96 & sleep 60; run STQC_s197 197 & sleep 60; run STQC_s300 300 & wait
E=/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/eval_inp3.py
ls_ok() { for n in "$@"; do [ -f runs/$n.pt ] && echo -n "$n,"; done | sed 's/,$//'; }
{ echo "=== STQC (students mirrored on all regimes + mirror-domain flag, teacher TQU) vs STQU (same teacher, students without the mirror)"; CX_NOSAVEQ=1 $PY $E $(ls_ok STQU_s96 STQU_s197 STQU_s300) $(ls_ok STQC_s96 STQC_s197 STQC_s300); echo "=== STQC vs the controls STQ0"; CX_NOSAVEQ=1 $PY $E $(ls_ok STQ0_s96 STQ0_s197 STQ0_s300 STQ0_s400) $(ls_ok STQC_s96 STQC_s197 STQC_s300); } > logs/stqc_eval.log 2>&1
echo "STQC_END $(date -u +%H:%M)" >> $ST
