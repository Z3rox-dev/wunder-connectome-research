#!/bin/bash
# 11-10 PRODUCTION v1, F-step variants from the same main-stage students (runs on s2 next to prod_v1_s2.sh):
#   N = F-step with the ORIGINAL RT70a F teachers (E8ARTK.orig / LTARTK.orig: cross-fitted, no memorised valid labels)
#   X = F-step with those teachers mixed with CROSS-FITTED near experts/gates (valid_tchMXAX.npy / valid_tchMXBX.npy built on main by mix_xfit.py)
# (prod_v1_s2.sh itself makes variant L = F teachers mixed with experts trained on all valid = in-sample; kept only as a probe)
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/prod_v1_fvar.status
until grep -q "MAIN3_DONE\|FAIL" logs/prod_v1.status 2>/dev/null; do sleep 30; done
grep -q MAIN3_DONE logs/prod_v1.status || { echo "MAIN_FAIL" >> $ST; exit 1; }
ln -sf /dev/shm/far_n10/train_tchE8A.npy /dev/shm/train_tchFAF.npy; ln -sf /dev/shm/far_n10/train_tchLTA.npy /dev/shm/train_tchFBF.npy
ln -sf /dev/shm/train_tchMXA.npy /dev/shm/train_tchMXAX.npy; ln -sf /dev/shm/train_tchMXB.npy /dev/shm/train_tchMXBX.npy
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
F="$C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7"
fs() {   # fs NAME TEACHER "head flags" INIT
  $PY train.py --name $1 $F --teacher $2 $3 --init runs/$4_last.pt > logs/$1.log 2>&1; [ -f runs/$1.pt ] && echo "$1_DONE" >> $ST || echo "$1_FAIL" >> $ST
}
fs MB15N_s96 /dev/shm/train_tchFBF.npy "--sx 256,2048 --tick 3 --nb 15" MB15_s96
fs MB25N_s197 /dev/shm/train_tchFBF.npy "--sx 256,2048 --tick 1 --nb 25" MB25_s197
fs MA15N_s96 /dev/shm/train_tchFAF.npy "--tick 3 --nb 15" MA15_s96
until [ -s /dev/shm/valid_tchMXAX.npy ] && [ -s /dev/shm/valid_tchMXBX.npy ] && [ -f /dev/shm/MXX_READY ]; do sleep 20; done
fs MB15X_s96 /dev/shm/train_tchMXBX.npy "--sx 256,2048 --tick 3 --nb 15" MB15_s96
fs MB25X_s197 /dev/shm/train_tchMXBX.npy "--sx 256,2048 --tick 1 --nb 25" MB25_s197
fs MA15X_s96 /dev/shm/train_tchMXAX.npy "--tick 3 --nb 15" MA15_s96
until [ -f runs/MA25_s197_last.pt ] && grep -q "DONE best" logs/MA25_s197.log; do sleep 20; done
fs MA25N_s197 /dev/shm/train_tchFAF.npy "--tick 1 --nb 25" MA25_s197
fs MA25X_s197 /dev/shm/train_tchMXAX.npy "--tick 1 --nb 25" MA25_s197
echo FVAR_DONE >> $ST
