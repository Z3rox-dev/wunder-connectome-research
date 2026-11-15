#!/bin/bash
# F step (3 epochs on valid only, production recipe of ct3rest.sh) of agy's CT4 students, cross-fitted CT3F valid teacher.  One after the other (short runs).
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_fct4.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
TF=/dev/shm/tch/train_tchCT3F.npy
f() { n=$1; cell=$2; seed=$3
  $PY -u agy_exp/train_wlob5.py --name ${n/CT4/CT4F} --outdir /workspace/cx/runs_x --cell $cell $W5 --mirror "" --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --init audit_wl5/$n.pt --seed $seed --evals 1 > logs/${n/CT4/CT4F}.log 2>&1
  grep -q "^DONE" logs/${n/CT4/CT4F}.log && [ -s runs_x/${n/CT4/CT4F}.pt ] && st "FCT4_OK ${n/CT4/CT4F}" || st "FCT4_FAIL ${n/CT4/CT4F}"; }
st FCT4_START
f PW5CT4_s96 rglru-H192-k4-c1536-g80 96
f PW5GCT4_s197 gla-H6-k8-d32-c1536-g60 197
f PW5CT4_s300 rglru-H192-k4-c1536-g60 300
st FCT4_DONE
