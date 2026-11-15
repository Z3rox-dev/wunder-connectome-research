#!/bin/bash
# fit-only students (recipe of STW5N_s96 / agy's STW5CT4N_s96, seed 96) of the PRODUCTION teachers CT2 and CT3: twins of STW5CT4N_s96 that isolate the teacher generation.
# The student never sees hold or valid rows; the teacher members did (nearly clean: only what the teacher's function carries onto fit inputs).
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_ctn.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
B="--cell rglru-H192-k4-c1536-g80 --layers 3 --hid 192 --epochs 8.0 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0 --mirror \"\" --odrop 0.04 --ema 0.995 --wd 0.015 --seed 96 --evals 1 --outdir /workspace/cx/runs_x --kd 30 --addvalid \"\" --vrep 0"
stu() { n=$1; t=$2
  eval "$PY -u agy_exp/train_wlob5.py --name $n $B --teacher $t" > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "CTN_OK $n"; else st "CTN_FAIL $n"; fi; }
ntr() { ps -eo args | grep -c "[t]rain_wlob5.py --name"; }
st CTN_START
[ "$(ntr)" -le 1 ] || { st "CTN_ABORT too many trainings"; exit 1; }
( stu STW5CT2N_s96 /dev/shm/tch/train_tchCT2.npy ) &
sleep 60
( stu STW5CT3N_s96 /dev/shm/tch/train_tchCT3.npy ) &
wait
st CTN_DONE
