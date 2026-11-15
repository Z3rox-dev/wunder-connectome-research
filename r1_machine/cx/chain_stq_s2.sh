#!/bin/bash
# 11-10 (s2): HONEST student-level judge of the mirror (in-period: train + V1 x3, V2 never seen).  Teachers: TQ0 = 0.5 * E8IP + 0.5 * mean(QDF x3)  (control),
# TQM = 0.5 * E8IP + 0.5 * mean(QDFM x3, QDFMR x3)  (mirror members).  Students (STE8 recipe + exact volume decode): STQ0_s96/s197 (teacher TQ0, no mirror) vs STQM_s96/s197 (teacher TQM, mirror r1-r3).
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1 CX_QTD=1; PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/stq.status; echo "START $(date -u +%H:%M)" >> $ST
fail() { echo "$1_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }
for f in /dev/shm/train_tchE8IP.npy /dev/shm/valid_tchE8IP.npy; do n=0; until [ -s $f ]; do sleep 20; n=$((n+1)); [ $n -gt 180 ] && fail file; done; done
sleep 30; while ps -eo args | grep -q "[t]rain.py --name\|[e]val_inp"; do sleep 20; done; sleep 5
$PY mix_qtd.py TQ0 E8IP QDF_s96,QDF_s197,QDF_s300 0.5 all /dev/shm > logs/mix_TQ0.log 2>&1 &
P1=$!; sleep 20
$PY mix_qtd.py TQM E8IP QDFM_s96,QDFM_s197,QDFM_s300,QDFMR_s96,QDFMR_s197,QDFMR_s300 0.5 all /dev/shm > logs/mix_TQM.log 2>&1 &
P2=$!; wait $P1; wait $P2; grep -q MIXQ_DONE logs/mix_TQ0.log || fail TQ0; grep -q MIXQ_DONE logs/mix_TQM.log || fail TQM; echo "MIX_DONE $(date -u +%H:%M)" >> $ST
K="--hid 192 --layers 2 --cell mingru-H192 --epochs 14 --bs 16 --nb 15 --chunk 1000 --lr 1e-3 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --addvalid v1 --vrep 3 --evals 2 --unmix 1 --hier 128 --sside 48 --kdreg 0.5,0.5,0.5,2 --dist 1.0 --fast 1 --graph 1 --compile 1"
MIRR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
run() { $PY train.py --name $1 $K $3 --teacher /dev/shm/train_tch$2.npy --seed $4 > logs/$1.log 2>&1 && echo "$1_DONE $(date -u +%H:%M)" >> $ST || echo "$1_FAIL $(date -u +%H:%M)" >> $ST; }
run STQ0_s96 TQ0 "" 96 & sleep 60; run STQM_s96 TQM "$MIRR" 96 & sleep 60; run STQM_s197 TQM "$MIRR" 197 & wait
run STQ0_s197 TQ0 "" 197
echo "STQ_END $(date -u +%H:%M)" >> $ST
