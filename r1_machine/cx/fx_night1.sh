#!/bin/bash
# r1 night round 1 (honest students, teacher TQU, seed 96; reference STW5T_s96 = fit + V1x3, kd 30): which recipe is best on the TRAIN-period holdout?
#   STW5N_s96   : no valid sequences at all (fit only)
#   STW5K10_s96 : kd 10        STW5K0_s96 : kd 0 (labels only)
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
PY=/venv/main/bin/python
B="--cell rglru-H192-k4-c1536-g80 --layers 3 --hid 192 --epochs 8.0 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0 --mirror \"\" --odrop 0.04 --ema 0.995 --wd 0.015 --teacher /dev/shm/tch/train_tchTQU.npy --seed 96 --evals 2 --outdir /workspace/cx/runs_x"
run() { n=$1; shift; eval "$PY -u agy_exp/train_wlob5.py --name $n $B $@" > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> logs/fx_night1.log 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> logs/fx_night1.log 2>&1; echo "NIGHT1_OK $n $(date -u +%FT%TZ)" >> logs/fx_night1.log; else echo "NIGHT1_FAIL $n $(date -u +%FT%TZ)" >> logs/fx_night1.log; fi; }
( run STW5N_s96 --kd 30 --addvalid '""' --vrep 0 ) &
sleep 30
( run STW5K10_s96 --kd 10 --addvalid v1 --vrep 3 ) &
sleep 30
( run STW5K0_s96 --kd 0 --addvalid v1 --vrep 3 ) &
wait
echo "NIGHT1_DONE $(date -u +%FT%TZ)" >> logs/fx_night1.log
