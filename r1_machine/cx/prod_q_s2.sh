#!/bin/bash
# 11-10 PRODUCTION "exact volume decode" (runs on s2), A side only.  Steps, each with a marker in logs/prod_q.status:
#   1. label members LQA s400/s500/s600 here (LE8A recipe: train + all valid x3, CX_QTD=1); LQA s96/s197/s300 come from main (rsync into runs/).
#   2. main-stage teacher MQA = 0.5 * E8A + 0.5 * mean(6 LQA)  (mix_qtd.py, /dev/shm).
#   3. students with the RT70a recipes and the exact decode: MA15Q_s96 (tick 3, nb 15), MA25Q_s197 (tick 1, nb 25), MA15Q_s300 (second seed).
#   4. F-step on valid with the cross-fitted teacher /dev/shm/valid_tchMQAF.npy (built on main from E8ARTK.orig + QDF/QDW members; this script waits for the file).
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1 CX_QTD=1
PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/prod_q.status
fail() { echo "$1_FAIL" >> $ST; exit 1; }
waitf() { n=0; until [ -s "$1" ]; do sleep 20; n=$((n+1)); [ $n -gt 540 ] && fail "timeout_$(basename $1)"; done; }
K="--addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --hier 128 --dist 1.0 --fast 1 --graph 1 --evals 4"
for s in 400 500 600; do $PY train.py --name LQA_s$s $K --seed $s > logs/LQA_s$s.log 2>&1 & sleep 20; done; wait
for s in 400 500 600; do [ -f runs/LQA_s$s.pt ] || fail LQA_s$s; done; echo MEMBERS_S2_DONE >> $ST
for s in 96 197 300; do waitf runs/LQA_s$s.pt; done; sleep 5
for f in train_tchE8A valid_tchE8A; do [ -s /dev/shm/$f.npy ] || fail file_$f; done
$PY mix_qtd.py MQA E8A LQA_s96,LQA_s197,LQA_s300,LQA_s400,LQA_s500,LQA_s600 0.5 all /dev/shm > logs/mix_MQA.log 2>&1 || fail MQA
grep -q MIXQ_DONE logs/mix_MQA.log || fail MQA_incomplete; echo MIX_DONE >> $ST
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
M="$C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
F="$C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7"
$PY train.py --name MA15Q_s96 $M --teacher /dev/shm/train_tchMQA.npy --tick 3 --nb 15 --seed 96 > logs/MA15Q_s96.log 2>&1 &
sleep 60
$PY train.py --name MA25Q_s197 $M --teacher /dev/shm/train_tchMQA.npy --tick 1 --nb 25 --seed 197 > logs/MA25Q_s197.log 2>&1 &
sleep 60
$PY train.py --name MA15Q_s300 $M --teacher /dev/shm/train_tchMQA.npy --tick 3 --nb 15 --seed 300 > logs/MA15Q_s300.log 2>&1 &
wait
for n in MA15Q_s96 MA25Q_s197 MA15Q_s300; do [ -f runs/${n}_last.pt ] || fail $n; done; echo STUDENTS_DONE >> $ST
waitf /dev/shm/valid_tchMQAF.npy; sleep 5; ln -sf /dev/shm/train_tchMQA.npy /dev/shm/train_tchMQAF.npy
$PY train.py --name MA15QF_s96 $F --teacher /dev/shm/train_tchMQAF.npy --tick 3 --nb 15 --init runs/MA15Q_s96_last.pt > logs/MA15QF_s96.log 2>&1 || fail MA15QF_s96
$PY train.py --name MA25QF_s197 $F --teacher /dev/shm/train_tchMQAF.npy --tick 1 --nb 25 --init runs/MA25Q_s197_last.pt > logs/MA25QF_s197.log 2>&1 || fail MA25QF_s197
$PY train.py --name MA15QF_s300 $F --teacher /dev/shm/train_tchMQAF.npy --tick 3 --nb 15 --init runs/MA15Q_s300_last.pt > logs/MA15QF_s300.log 2>&1 || fail MA15QF_s300
echo PROD_Q_DONE >> $ST
