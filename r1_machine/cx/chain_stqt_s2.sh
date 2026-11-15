#!/bin/bash
# 11-11 (s2): honest student-level judge, variant T = students WITHOUT the mirror, per-regime teacher TQR (r0: control teacher TQ0; r1-r3: teacher with 16-epoch mirror members).
# Question: do the r1/r2/r3 gains of the better teacher survive without the r0 loss that the mirror causes in the student?  Evaluation vs STQ0 x4 -> logs/stqt_eval.log.  Markers: logs/stqt.status
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1 CX_QTD=1; PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/stqt.status; echo "START $(date -u +%H:%M)" >> $ST
while ps -eo args | grep -q "[t]rain.py --name\|[m]ix_qtd\|[e]val_inp3"; do sleep 20; done; sleep 5
[ -s /dev/shm/train_tchTQR.npy ] || { echo "TQR_MISSING" >> $ST; exit 1; }
K="--hid 192 --layers 2 --cell mingru-H192 --epochs 14 --bs 16 --nb 15 --chunk 1000 --lr 1e-3 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --addvalid v1 --vrep 3 --evals 2 --unmix 1 --hier 128 --sside 48 --kdreg 0.5,0.5,0.5,2 --dist 1.0 --fast 1 --graph 1 --compile 1"
run() { $PY train.py --name $1 $K $3 --teacher /dev/shm/train_tch$2.npy --seed $4 > logs/$1.log 2>&1 && echo "$1_DONE $(date -u +%H:%M)" >> $ST || { $PY train.py --name $1 $K $3 --teacher /dev/shm/train_tch$2.npy --seed $4 > logs/$1.log 2>&1 && echo "$1_DONE(retry) $(date -u +%H:%M)" >> $ST || echo "$1_FAIL $(date -u +%H:%M)" >> $ST; }; }
run STQT_s96 TQR "" 96 & sleep 60; run STQT_s197 TQR "" 197 & sleep 60; run STQT_s300 TQR "" 300 & wait
E=/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/eval_inp3.py
ls_ok() { for n in "$@"; do [ -f runs/$n.pt ] && echo -n "$n,"; done | sed 's/,$//'; }
{ echo "=== STQT (no mirror in the student; teacher: r0 control, r1-r3 with 16-epoch mirror members) vs STQ0"; CX_NOSAVEQ=1 $PY $E $(ls_ok STQ0_s96 STQ0_s197 STQ0_s300 STQ0_s400) $(ls_ok STQT_s96 STQT_s197 STQT_s300); } > logs/stqt_eval.log 2>&1
echo "STQT_END $(date -u +%H:%M)" >> $ST
