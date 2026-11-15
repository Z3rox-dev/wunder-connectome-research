#!/bin/bash
# 11-12 sera (sessione Claude): studenti di produzione dal MAESTRO CONDIZIONATO ALLA FASE (CT), su main: PW3CT_s96 (WLOB3-HZ), PW2CT_s197 (WLOB2), MA15CT_s96 (minGRU r0), ciascuno seguito dal passo F con CTF.
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
PY=/venv/main/bin/python; ST=logs/night_main.status; T=ct/train_tchCT.npy; TF=ct/train_tchCTF.npy
until [ -f ct/CT_COPIED ]; do sleep 20; done
echo "CT_MAIN_START $(date -u +%FT%TZ)" >> $ST
run() { n=$1; shift; for try in 1 2 3; do grep -q "^DONE" logs/$n.log 2>/dev/null && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && return 0; echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST; done; return 1; }
W3="--cell rglru-H192-k4-c1536 --um_var 3 --hz 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
( run PW3CT_s96 $PY agy_exp/train_wlob3.py --name PW3CT_s96 $W3 --odrop 0.04 --epochs 8 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T --seed 96 --evals 1 \
  && run PW3CTF_s96 $PY agy_exp/train_wlob3.py --name PW3CTF_s96 $W3 --odrop 0.03 --ema 0.98 --epochs 3 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --init agy_exp/runs/PW3CT_s96.pt --seed 96 --evals 1 ) &
sleep 50
( run PW2CT_s197 $PY agy_exp/train_wlob2.py --name PW2CT_s197 --odrop 0.04 --epochs 9.5 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T --kd 30 --kdreg 1.0,0.75,0.75,2.0 --seed 197 --evals 2 \
  && run PW2CTF_s197 $PY agy_exp/train_wlob2.py --name PW2CTF_s197 --odrop 0.03 --ema 0.98 --epochs 3 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --kd 30 --kdreg 1.0,0.75,0.75,2.0 --init agy_exp/runs/PW2CT_s197.pt --seed 197 --evals 1 ) &
sleep 50
( export CX_QTD=1; run MA15CT_s96 $PY train.py --name MA15CT_s96 $C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2 --teacher $T --tick 3 --nb 15 --seed 96 \
  && run MA15CTF_s96 $PY train.py --name MA15CTF_s96 $C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7 --teacher $TF --tick 3 --nb 15 --init runs/MA15CT_s96_last.pt ) &
wait
ok=1; for n in PW3CTF_s96 PW2CTF_s197 MA15CTF_s96; do grep -q "^DONE" logs/$n.log || ok=0; done
[ $ok = 1 ] && echo "CT_MAIN_DONE $(date -u +%FT%TZ)" >> $ST || echo "CT_MAIN_FAIL $(date -u +%FT%TZ)" >> $ST
