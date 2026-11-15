#!/bin/bash
# 11-12 sera (sessione Claude): studenti dal maestro CT su s2: MA25CT_s197 (minGRU r0), PW3CT_s197, PW2CT_s300 (secondi semi), ciascuno + passo F con CTF.
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/night_s2.status; OUT=/dev/shm/cl_r; T=$OUT/train_tchCT.npy; TF=$OUT/train_tchCTF.npy
until [ -f $OUT/CT_READY ]; do sleep 20; done
ln -sfn $OUT/train_tchCT.npy $OUT/train_tchCTF.npy
echo "CT_S2_START $(date -u +%FT%TZ)" >> $ST
run() { n=$1; shift; for try in 1 2 3; do grep -q "^DONE" logs/$n.log 2>/dev/null && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && return 0; echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST; done; return 1; }
W3="--cell rglru-H192-k4-c1536 --um_var 3 --hz 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
( export CX_QTD=1; run MA25CT_s197 $PY train.py --name MA25CT_s197 $C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2 --teacher $T --tick 1 --nb 25 --seed 197 \
  && run MA25CTF_s197 $PY train.py --name MA25CTF_s197 $C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7 --teacher $TF --tick 1 --nb 25 --init runs/MA25CT_s197_last.pt ) &
sleep 50
( run PW3CT_s197 $PY agy_exp/train_wlob3.py --name PW3CT_s197 --outdir $OUT $W3 --odrop 0.04 --epochs 8 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T --seed 197 --evals 1 \
  && run PW3CTF_s197 $PY agy_exp/train_wlob3.py --name PW3CTF_s197 --outdir $OUT $W3 --odrop 0.03 --ema 0.98 --epochs 3 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --init $OUT/PW3CT_s197.pt --seed 197 --evals 1 ) &
sleep 50
( run PW2CT_s300 $PY agy_exp/train_wlob2.py --name PW2CT_s300 --outdir $OUT --odrop 0.04 --epochs 9.5 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T --kd 30 --kdreg 1.0,0.75,0.75,2.0 --seed 300 --evals 2 \
  && run PW2CTF_s300 $PY agy_exp/train_wlob2.py --name PW2CTF_s300 --outdir $OUT --odrop 0.03 --ema 0.98 --epochs 3 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --kd 30 --kdreg 1.0,0.75,0.75,2.0 --init $OUT/PW2CT_s300.pt --seed 300 --evals 1 ) &
wait
ok=1; for n in MA25CTF_s197 PW3CTF_s197 PW2CTF_s300; do grep -q "^DONE" logs/$n.log || ok=0; done
[ $ok = 1 ] && echo "CT_S2_DONE $(date -u +%FT%TZ)" >> $ST || echo "CT_S2_FAIL $(date -u +%FT%TZ)" >> $ST
