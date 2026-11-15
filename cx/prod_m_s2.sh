#!/bin/bash
# 11-10 PRODUCTION "bid/ask mirror" (runs on s2), A side only; same front-end and kernel as RT85 (CX_QTD=1), every training with --mirror exact --pmirror 0.5.  Markers in logs/prod_m.status:
#   1. label members LQM s400/s500/s600 here (LE8A recipe: train + all valid x3) while main trains s96/s197/s300 and rsyncs them into runs/.
#   2. teacher MQM = 0.5 * E8A + 0.5 * mean(LQM members)  (mix_qtd.py, /dev/shm).
#   3. students MA15M_s96 (tick 3, nb 15), MA25M_s197 (tick 1, nb 25), MA15M_s300, with the mirror.
#   4. F-step on valid with the cross-fitted teacher of RT85 (/dev/shm/valid_tchMQAF.npy), with the mirror.
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1 CX_QTD=1
PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/prod_m.status; MIRR="--mirror exact --pmirror 0.5"; echo "START $(date -u +%H:%M)" >> $ST
fail() { echo "$1_FAIL" >> $ST; exit 1; }
waitf() { n=0; until [ -s "$1" ]; do sleep 20; n=$((n+1)); [ $n -gt 540 ] && fail "timeout_$(basename $1)"; done; }
K="--addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --hier 128 --dist 1.0 --fast 1 --graph 1 --evals 4"
for s in 400 500 600; do $PY train.py --name LQM_s$s $K $MIRR --seed $s > logs/LQM_s$s.log 2>&1 & sleep 45; done; wait
ok=""; for s in 400 500 600; do [ -f runs/LQM_s$s.pt ] && ok="$ok LQM_s$s"; done; [ $(echo $ok | wc -w) -ge 2 ] || fail members_local; echo "MEMBERS_LOCAL_DONE$ok $(date -u +%H:%M)" >> $ST
n=0; until [ $(ls runs/LQM_s96.pt runs/LQM_s197.pt runs/LQM_s300.pt 2>/dev/null | wc -l) -ge 2 ] || [ -f logs/prod_m.go ]; do sleep 20; n=$((n+1)); [ $n -gt 180 ] && break; done; sleep 15
MEM=$(for s in 96 197 300 400 500 600; do [ -f runs/LQM_s$s.pt ] && echo -n "LQM_s$s,"; done | sed 's/,$//'); [ $(echo $MEM | tr ',' ' ' | wc -w) -ge 4 ] || fail members_total
for f in train_tchE8A valid_tchE8A valid_tchMQAF; do [ -s /dev/shm/$f.npy ] || fail file_$f; done
$PY mix_qtd.py MQM E8A $MEM 0.5 all /dev/shm > logs/mix_MQM.log 2>&1 || fail MQM
grep -q MIXQ_DONE logs/mix_MQM.log || fail MQM_incomplete; echo "MIX_DONE $MEM $(date -u +%H:%M)" >> $ST
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1 $MIRR"
M="$C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
F="$C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7"
$PY train.py --name MA15M_s96 $M --teacher /dev/shm/train_tchMQM.npy --tick 3 --nb 15 --seed 96 > logs/MA15M_s96.log 2>&1 &
sleep 60
$PY train.py --name MA25M_s197 $M --teacher /dev/shm/train_tchMQM.npy --tick 1 --nb 25 --seed 197 > logs/MA25M_s197.log 2>&1 &
sleep 60
$PY train.py --name MA15M_s300 $M --teacher /dev/shm/train_tchMQM.npy --tick 3 --nb 15 --seed 300 > logs/MA15M_s300.log 2>&1 &
wait
for n in MA15M_s96 MA25M_s197 MA15M_s300; do [ -f runs/${n}_last.pt ] || fail $n; done; echo "STUDENTS_DONE $(date -u +%H:%M)" >> $ST
$PY train.py --name MA15MF_s96 $F --teacher /dev/shm/train_tchMQAF.npy --tick 3 --nb 15 --init runs/MA15M_s96_last.pt > logs/MA15MF_s96.log 2>&1 || fail MA15MF_s96
$PY train.py --name MA25MF_s197 $F --teacher /dev/shm/train_tchMQAF.npy --tick 1 --nb 25 --init runs/MA25M_s197_last.pt > logs/MA25MF_s197.log 2>&1 || fail MA25MF_s197
$PY train.py --name MA15MF_s300 $F --teacher /dev/shm/train_tchMQAF.npy --tick 3 --nb 15 --init runs/MA15M_s300_last.pt > logs/MA15MF_s300.log 2>&1 || fail MA15MF_s300
echo "PROD_M_DONE $(date -u +%H:%M)" >> $ST
