#!/bin/bash
# 11-10 PRODUCTION v1 (runs on s2): near/far mixture teachers on top of the RT70a teachers (A: E8A, B: LTA; F-step: E8ARTK.orig / LTARTK.orig),
# then the RT70a student recipes (A: TK15E s96, TK25 s197; B: TK15E s96, TK25 s197 with sx) and their F-steps. Markers in logs/prod_v1.status (X_DONE / X_FAIL).
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/prod_v1.status
fail() { echo "$1_FAIL" >> $ST; exit 1; }
NEAR="NEARP_s96,NEARP_s197,NEARP_s300,NEARP_s400"; GATE="GATEP_s96,GATEP_s197"
CO="0.875,0,1.1;0.75,0.125,1.0;0.75,0,1.05;0.6,0.375,1.1"
for n in NEARP_s96 NEARP_s197 NEARP_s300 NEARP_s400 GATEP_s96 GATEP_s197; do [ -f runs/$n.pt ] || fail missing_$n; done
# wait until no training is running on this GPU (the mixing needs the memory)
while ps -eo args | grep -q "[t]rain.py --name"; do sleep 30; done
$PY mix_teacher3.py MXA FA $NEAR $GATE "$CO" all /dev/shm > logs/mix_MXA.log 2>&1 &
P1=$!; sleep 30
$PY mix_teacher3.py MXB FB $NEAR $GATE "$CO" all /dev/shm > logs/mix_MXB.log 2>&1 &
P2=$!; wait $P1 || fail MXA; wait $P2 || fail MXB
$PY mix_teacher3.py MXAF FAF $NEAR $GATE "$CO" valid /dev/shm > logs/mix_MXAF.log 2>&1 || fail MXAF
$PY mix_teacher3.py MXBF FBF $NEAR $GATE "$CO" valid /dev/shm > logs/mix_MXBF.log 2>&1 || fail MXBF
ln -sf /dev/shm/train_tchMXA.npy /dev/shm/train_tchMXAF.npy; ln -sf /dev/shm/train_tchMXB.npy /dev/shm/train_tchMXBF.npy
for f in train_tchMXA valid_tchMXA valid_tchMXAF train_tchMXB valid_tchMXB valid_tchMXBF; do [ -s /dev/shm/$f.npy ] || fail file_$f; done
echo MIX_DONE >> $ST
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
M="$C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
F="$C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7"
$PY train.py --name MB15_s96 $M --teacher /dev/shm/train_tchMXB.npy --sx 256,2048 --tick 3 --nb 15 --seed 96 > logs/MB15_s96.log 2>&1 &
sleep 60
$PY train.py --name MB25_s197 $M --teacher /dev/shm/train_tchMXB.npy --sx 256,2048 --tick 1 --nb 25 --seed 197 > logs/MB25_s197.log 2>&1 &
sleep 60
$PY train.py --name MA15_s96 $M --teacher /dev/shm/train_tchMXA.npy --tick 3 --nb 15 --seed 96 > logs/MA15_s96.log 2>&1 &
wait
for n in MB15_s96 MB25_s197 MA15_s96; do [ -f runs/${n}_last.pt ] || fail $n; done
echo MAIN3_DONE >> $ST
$PY train.py --name MA25_s197 $M --teacher /dev/shm/train_tchMXA.npy --tick 1 --nb 25 --seed 197 > logs/MA25_s197.log 2>&1 &
sleep 60
$PY train.py --name MB15F_s96 $F --teacher /dev/shm/train_tchMXBF.npy --sx 256,2048 --tick 3 --nb 15 --init runs/MB15_s96_last.pt > logs/MB15F_s96.log 2>&1
$PY train.py --name MB25F_s197 $F --teacher /dev/shm/train_tchMXBF.npy --sx 256,2048 --tick 1 --nb 25 --init runs/MB25_s197_last.pt > logs/MB25F_s197.log 2>&1
$PY train.py --name MA15F_s96 $F --teacher /dev/shm/train_tchMXAF.npy --tick 3 --nb 15 --init runs/MA15_s96_last.pt > logs/MA15F_s96.log 2>&1
for n in MB15F_s96 MB25F_s197 MA15F_s96; do [ -f runs/$n.pt ] || fail $n; done
echo F3_DONE >> $ST
wait
[ -f runs/MA25_s197_last.pt ] || fail MA25_s197
$PY train.py --name MA25F_s197 $F --teacher /dev/shm/train_tchMXAF.npy --tick 1 --nb 25 --init runs/MA25_s197_last.pt > logs/MA25F_s197.log 2>&1
[ -f runs/MA25F_s197.pt ] || fail MA25F_s197
echo PROD_V1_DONE >> $ST
