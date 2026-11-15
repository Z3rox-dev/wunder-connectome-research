#!/bin/bash
# 11-10 SECOND ROUND of the "mirror" production (runs on s2): mirror on ALL regimes, label members with 12 epochs (QDFM12 in-period: ensemble +.0019 vs +.0014 at 8 epochs).
#   0. wait for the honest student judge (chain_stq_s2.sh) and EVALUATE it here (logs/stq_eval.log).
#   1. members LQN s400/s500/s600 (one automatic retry each); LQN s96/s197/s300 come from main.
#   2. teachers MQN = 0.5 * E8A + 0.5 * mean(LQN) (A), MQNB = 0.5 * LTA + 0.5 * mean(LQN) (B).
#   3. students with the mirror on all regimes: MA15N_s96, MA25N_s197, MB15N_s96, then MB25N_s197, MA15N_s300 (one automatic retry each).
#   4. F-steps without the mirror, cross-fitted teachers of the first round (valid_tchMQMF / valid_tchMQMBF).   Markers: logs/prod_n.status
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/prod_n.status; MIRR="--mirror exact --pmirror 0.5"; echo "START $(date -u +%H:%M)" >> $ST
fail() { echo "$1_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }
until grep -q "STQ_END\|TQ0_FAIL\|TQM_FAIL\|file_FAIL" logs/stq.status 2>/dev/null; do sleep 20; done
while ps -eo args | grep -q "[t]rain.py --name"; do sleep 20; done; sleep 5
CX_NOSAVEQ=1 CX_QTD=1 $PY /tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/eval_inp3.py STQ0_s96,STQ0_s197 STQM_s96,STQM_s197 > logs/stq_eval.log 2>&1; echo "STQ_EVAL_DONE $(date -u +%H:%M)" >> $ST
K="--addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 12 --maskw data/train_pm.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --hier 128 --dist 1.0 --fast 1 --graph 1 --evals 4"
mem() { CX_QTD=1 $PY train.py --name LQN_s$1 $K $MIRR --seed $1 > logs/LQN_s$1.log 2>&1; }
for s in 400 500 600; do mem $s & sleep 45; done; wait
for s in 400 500 600; do [ -f runs/LQN_s$s.pt ] || { echo "RETRY LQN_s$s $(date -u +%H:%M)" >> $ST; mem $s; }; done
ok=""; for s in 400 500 600; do [ -f runs/LQN_s$s.pt ] && ok="$ok LQN_s$s"; done; [ $(echo $ok | wc -w) -ge 2 ] || fail members_local; echo "MEMBERS_LOCAL_DONE$ok $(date -u +%H:%M)" >> $ST
n=0; until [ $(ls runs/LQN_s96.pt runs/LQN_s197.pt runs/LQN_s300.pt 2>/dev/null | wc -l) -ge 3 ] || [ -f logs/prod_n.go ]; do sleep 20; n=$((n+1)); [ $n -gt 120 ] && break; done; sleep 15
MEM=$(for s in 96 197 300 400 500 600; do [ -f runs/LQN_s$s.pt ] && echo -n "LQN_s$s,"; done | sed 's/,$//'); [ $(echo $MEM | tr ',' ' ' | wc -w) -ge 4 ] || fail members_total
for f in train_tchE8A valid_tchE8A train_tchLTA valid_tchLTA valid_tchMQMF valid_tchMQMBF; do [ -s /dev/shm/$f.npy ] || fail file_$f; done
CX_QTD=1 $PY mix_qtd.py MQN E8A $MEM 0.5 all /dev/shm > logs/mix_MQN.log 2>&1 &
P1=$!; sleep 20
CX_QTD=1 $PY mix_qtd.py MQNB LTA $MEM 0.5 all /dev/shm > logs/mix_MQNB.log 2>&1 &
P2=$!; wait $P1; wait $P2
grep -q MIXQ_DONE logs/mix_MQN.log || fail MQN; grep -q MIXQ_DONE logs/mix_MQNB.log || fail MQNB; echo "MIX_DONE $MEM $(date -u +%H:%M)" >> $ST
ln -sf /dev/shm/train_tchMQN.npy /dev/shm/train_tchMQNF.npy; ln -sf /dev/shm/train_tchMQNB.npy /dev/shm/train_tchMQNBF.npy; ln -sf /dev/shm/valid_tchMQMF.npy /dev/shm/valid_tchMQNF.npy; ln -sf /dev/shm/valid_tchMQMBF.npy /dev/shm/valid_tchMQNBF.npy
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
M="$C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
F="$C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7"
stu() {      # stu NAME QTD TEACHER SEED "head flags"
  CX_QTD=$2 $PY train.py --name $1 $M $MIRR --teacher /dev/shm/train_tch$3.npy $5 --seed $4 > logs/$1.log 2>&1; }
fstep() {    # fstep NAME QTD TEACHER "head flags"
  CX_QTD=$2 $PY train.py --name ${1/N_/NF_} $F --teacher /dev/shm/train_tch$3.npy $4 --init runs/${1}_last.pt > logs/${1/N_/NF_}.log 2>&1 || CX_QTD=$2 $PY train.py --name ${1/N_/NF_} $F --teacher /dev/shm/train_tch$3.npy $4 --init runs/${1}_last.pt > logs/${1/N_/NF_}.log 2>&1 || fail ${1/N_/NF_}; }
stu MA15N_s96 1 MQN 96 "--tick 3 --nb 15" & sleep 60; stu MA25N_s197 1 MQN 197 "--tick 1 --nb 25" & sleep 60; stu MB15N_s96 0 MQNB 96 "--sx 256,2048 --tick 3 --nb 15" & wait
[ -f runs/MA15N_s96_last.pt ] || { echo "RETRY MA15N_s96" >> $ST; stu MA15N_s96 1 MQN 96 "--tick 3 --nb 15"; }
[ -f runs/MA25N_s197_last.pt ] || { echo "RETRY MA25N_s197" >> $ST; stu MA25N_s197 1 MQN 197 "--tick 1 --nb 25"; }
[ -f runs/MB15N_s96_last.pt ] || { echo "RETRY MB15N_s96" >> $ST; stu MB15N_s96 0 MQNB 96 "--sx 256,2048 --tick 3 --nb 15"; }
for n in MA15N_s96 MA25N_s197 MB15N_s96; do [ -f runs/${n}_last.pt ] || fail $n; done; echo "STUDENTS1_DONE $(date -u +%H:%M)" >> $ST
stu MB25N_s197 0 MQNB 197 "--sx 256,2048 --tick 1 --nb 25" & sleep 60; stu MA15N_s300 1 MQN 300 "--tick 3 --nb 15" & sleep 60
fstep MA15N_s96 1 MQNF "--tick 3 --nb 15"; fstep MA25N_s197 1 MQNF "--tick 1 --nb 25"; fstep MB15N_s96 0 MQNBF "--sx 256,2048 --tick 3 --nb 15"; echo "F1_DONE $(date -u +%H:%M)" >> $ST
wait
[ -f runs/MB25N_s197_last.pt ] || { echo "RETRY MB25N_s197" >> $ST; stu MB25N_s197 0 MQNB 197 "--sx 256,2048 --tick 1 --nb 25"; }
[ -f runs/MA15N_s300_last.pt ] || { echo "RETRY MA15N_s300" >> $ST; stu MA15N_s300 1 MQN 300 "--tick 3 --nb 15"; }
for n in MB25N_s197 MA15N_s300; do [ -f runs/${n}_last.pt ] || fail $n; done; echo "STUDENTS2_DONE $(date -u +%H:%M)" >> $ST
fstep MB25N_s197 0 MQNBF "--sx 256,2048 --tick 1 --nb 25"; fstep MA15N_s300 1 MQNF "--tick 3 --nb 15"
echo "PROD_N_DONE $(date -u +%H:%M)" >> $ST
