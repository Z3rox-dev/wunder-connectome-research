#!/bin/bash
# 11-10 PRODUCTION "bid/ask mirror" v2 (runs on s2): A side (small ticks, exact volume decode CX_QTD=1) AND B side (large tick, old front-end + sx 256,2048, CX_QTD=0).
# Mirror = --mirror exact --pmirror 0.5 --mirreg 1,2,3 (r0 excluded: its i1 is an asymmetric instrument).  Markers in logs/prod_m2.status.
#   0. wait for a free GPU; smoke tests of the STUDENT path with the mirror (A and B front-ends), 4 minutes each at most.
#   1. label members LQM s400/s500/s600 here; LQM s96/s197/s300 come from main (rsync into runs/).
#   2. main-stage teachers: MQM = 0.5 * E8A + 0.5 * mean(LQM)   (A side);  MQMB = 0.5 * LTA + 0.5 * mean(LQM)   (B side).
#   3. students with the mirror: batch 1 = MA15M_s96, MA25M_s197, MB15M_s96; batch 2 = MB25M_s197, MA15M_s300.
#   4. F-steps on valid with the cross-fitted teachers valid_tchMQMF / valid_tchMQMBF (built on main, shipped to /dev/shm; this script waits for them): XF = without the mirror (RT85 procedure), XG = with the mirror.
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/prod_m2.status; MIRR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"; echo "START $(date -u +%H:%M)" >> $ST
fail() { echo "$1_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }
waitf() { n=0; until [ -s "$1" ]; do sleep 20; n=$((n+1)); [ $n -gt 540 ] && fail "timeout_$(basename $1)"; done; }
while ps -eo args | grep -q "[t]rain.py --name\|[m]askmodel2m"; do sleep 20; done; sleep 100      # the QDM2 evaluation (cmp_q.py, started from main within ~40 s) must not overlap a graph-mode run
while ps -eo args | grep -q "[c]mp_q.py"; do sleep 10; done; sleep 5; echo "GPU_FREE $(date -u +%H:%M)" >> $ST
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
M="$C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
F="$C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7"
SMOKE=1
CX_QTD=1 timeout 240 $PY train.py --name SMOKE_A $M $MIRR --teacher /dev/shm/train_tchMQA.npy --tick 3 --nb 15 --seed 1 > logs/SMOKE_A.log 2>&1
smk() { if grep -a -q "b 20/" logs/$1.log; then echo "$1_OK $(date -u +%H:%M)" >> $ST; elif grep -a -q "Traceback\|Error" logs/$1.log; then echo "$1_FAIL $(date -u +%H:%M)" >> $ST; SMOKE=0; else echo "$1_SLOW $(date -u +%H:%M)" >> $ST; fi; }
smk SMOKE_A
CX_QTD=0 timeout 240 $PY train.py --name SMOKE_B $M $MIRR --teacher /dev/shm/train_tchLTA.npy --sx 256,2048 --tick 1 --nb 25 --seed 1 > logs/SMOKE_B.log 2>&1
smk SMOKE_B
rm -f runs/SMOKE_A*.pt runs/SMOKE_B*.pt; sleep 5
K="--addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --hier 128 --dist 1.0 --fast 1 --graph 1 --evals 4"
for s in 400 500 600; do CX_QTD=1 $PY train.py --name LQM_s$s $K $MIRR --seed $s > logs/LQM_s$s.log 2>&1 & sleep 45; done; wait
ok=""; for s in 400 500 600; do [ -f runs/LQM_s$s.pt ] && ok="$ok LQM_s$s"; done; [ $(echo $ok | wc -w) -ge 2 ] || fail members_local; echo "MEMBERS_LOCAL_DONE$ok $(date -u +%H:%M)" >> $ST
n=0; until [ $(ls runs/LQM_s96.pt runs/LQM_s197.pt runs/LQM_s300.pt 2>/dev/null | wc -l) -ge 3 ] || [ -f logs/prod_m2.go ]; do sleep 20; n=$((n+1)); [ $n -gt 120 ] && break; done; sleep 15
MEM=$(for s in 96 197 300 400 500 600; do [ -f runs/LQM_s$s.pt ] && echo -n "LQM_s$s,"; done | sed 's/,$//'); [ $(echo $MEM | tr ',' ' ' | wc -w) -ge 4 ] || fail members_total
for f in train_tchE8A valid_tchE8A train_tchLTA valid_tchLTA; do [ -s /dev/shm/$f.npy ] || fail file_$f; done
CX_QTD=1 $PY mix_qtd.py MQM E8A $MEM 0.5 all /dev/shm > logs/mix_MQM.log 2>&1 &
P1=$!; sleep 20
CX_QTD=1 $PY mix_qtd.py MQMB LTA $MEM 0.5 all /dev/shm > logs/mix_MQMB.log 2>&1 &
P2=$!; wait $P1; wait $P2
grep -q MIXQ_DONE logs/mix_MQM.log || fail MQM; grep -q MIXQ_DONE logs/mix_MQMB.log || fail MQMB; echo "MIX_DONE $MEM $(date -u +%H:%M)" >> $ST
ln -sf /dev/shm/train_tchMQM.npy /dev/shm/train_tchMQMF.npy; ln -sf /dev/shm/train_tchMQMB.npy /dev/shm/train_tchMQMBF.npy
[ $SMOKE = 1 ] || fail students_blocked_by_smoke
CX_QTD=1 $PY train.py --name MA15M_s96 $M $MIRR --teacher /dev/shm/train_tchMQM.npy --tick 3 --nb 15 --seed 96 > logs/MA15M_s96.log 2>&1 &
sleep 60
CX_QTD=1 $PY train.py --name MA25M_s197 $M $MIRR --teacher /dev/shm/train_tchMQM.npy --tick 1 --nb 25 --seed 197 > logs/MA25M_s197.log 2>&1 &
sleep 60
CX_QTD=0 $PY train.py --name MB15M_s96 $M $MIRR --teacher /dev/shm/train_tchMQMB.npy --sx 256,2048 --tick 3 --nb 15 --seed 96 > logs/MB15M_s96.log 2>&1 &
wait
for n in MA15M_s96 MA25M_s197 MB15M_s96; do [ -f runs/${n}_last.pt ] || fail $n; done; echo "STUDENTS1_DONE $(date -u +%H:%M)" >> $ST
CX_QTD=0 $PY train.py --name MB25M_s197 $M $MIRR --teacher /dev/shm/train_tchMQMB.npy --sx 256,2048 --tick 1 --nb 25 --seed 197 > logs/MB25M_s197.log 2>&1 &
sleep 60
CX_QTD=1 $PY train.py --name MA15M_s300 $M $MIRR --teacher /dev/shm/train_tchMQM.npy --tick 3 --nb 15 --seed 300 > logs/MA15M_s300.log 2>&1 &
sleep 60
waitf /dev/shm/valid_tchMQMF.npy; waitf /dev/shm/valid_tchMQMBF.npy
fstep() {      # fstep NAME QTD TEACHER "head flags"
  CX_QTD=$2 $PY train.py --name ${1/M_/MF_} $F --teacher /dev/shm/train_tch$3.npy $4 --init runs/${1}_last.pt > logs/${1/M_/MF_}.log 2>&1 || fail ${1/M_/MF_}
  CX_QTD=$2 $PY train.py --name ${1/M_/MG_} $F $MIRR --teacher /dev/shm/train_tch$3.npy $4 --init runs/${1}_last.pt > logs/${1/M_/MG_}.log 2>&1 || fail ${1/M_/MG_}
}
fstep MA15M_s96 1 MQMF "--tick 3 --nb 15"; fstep MA25M_s197 1 MQMF "--tick 1 --nb 25"; fstep MB15M_s96 0 MQMBF "--sx 256,2048 --tick 3 --nb 15"; echo "F1_DONE $(date -u +%H:%M)" >> $ST
wait
for n in MB25M_s197 MA15M_s300; do [ -f runs/${n}_last.pt ] || fail $n; done; echo "STUDENTS2_DONE $(date -u +%H:%M)" >> $ST
fstep MB25M_s197 0 MQMBF "--sx 256,2048 --tick 1 --nb 25"; fstep MA15M_s300 1 MQMF "--tick 3 --nb 15"
echo "PROD_M2_DONE $(date -u +%H:%M)" >> $ST
