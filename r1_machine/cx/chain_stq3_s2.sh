#!/bin/bash
# 11-11 (s2, after prod_t_s2.sh): honest student judge of the STUDENT front-end CX_QTD=3 (exact decode + old-unmix levels): students STQ3_s96/197/300 with CX_QTD=3 and the teacher TQU,
# compared with STQU (same teacher, CX_QTD=1 students) and with the controls STQ0.  If r0/r2 gain at student level, the C kernel variant is worth writing.  -> logs/stq3_eval.log, markers logs/stq3.status
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1; PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/stq3.status; echo "START $(date -u +%H:%M)" >> $ST
until grep -q "PROD_T_DONE\|_FAIL" logs/prod_t.status 2>/dev/null; do sleep 30; done
while ps -eo args | grep -q "[t]rain.py --name\|[m]ix_qtd\|[e]val_inp3"; do sleep 20; done; sleep 5
[ -s /dev/shm/train_tchTQU.npy ] || { echo "TQU_MISSING" >> $ST; exit 1; }
K="--hid 192 --layers 2 --cell mingru-H192 --epochs 14 --bs 16 --nb 15 --chunk 1000 --lr 1e-3 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --addvalid v1 --vrep 3 --evals 2 --unmix 1 --hier 128 --sside 48 --kdreg 0.5,0.5,0.5,2 --dist 1.0 --fast 1 --graph 1 --compile 1"
run() { CX_QTD=3 $PY train.py --name $1 $K --teacher /dev/shm/train_tchTQU.npy --seed $2 > logs/$1.log 2>&1 || CX_QTD=3 $PY train.py --name $1 $K --teacher /dev/shm/train_tchTQU.npy --seed $2 > logs/$1.log 2>&1; echo "$1 $(date -u +%H:%M)" >> $ST; }
run STQ3_s96 96 & sleep 60; run STQ3_s197 197 & sleep 60; run STQ3_s300 300 & wait
E=/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/eval_inp3.py
ls_ok() { for n in "$@"; do [ -f runs/$n.pt ] && echo -n "$n,"; done | sed 's/,$//'; }
{ echo "=== STQ3 (students with CX_QTD=3, teacher TQU) vs STQU (students with CX_QTD=1, same teacher)"; CX_NOSAVEQ=1 CX_QTD=3 $PY $E $(ls_ok STQU_s96 STQU_s197 STQU_s300) $(ls_ok STQ3_s96 STQ3_s197 STQ3_s300); echo "=== STQ3 vs the controls STQ0"; CX_NOSAVEQ=1 CX_QTD=3 $PY $E $(ls_ok STQ0_s96 STQ0_s197 STQ0_s300 STQ0_s400) $(ls_ok STQ3_s96 STQ3_s197 STQ3_s300); } > logs/stq3_eval.log 2>&1
echo "STQ3_END $(date -u +%H:%M)" >> $ST
