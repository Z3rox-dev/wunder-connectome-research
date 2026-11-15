#!/bin/bash
# start the z-readout-only honest student as soon as fewer than 3 trainings run on this box
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1 WL_W15=0,0,0,0
while true; do
  n=$(pgrep -fc "agy_exp/train_wlob5")
  [ "$n" -lt 3 ] && break
  sleep 60
done
nohup /venv/main/bin/python -u agy_exp/train_wlob5z.py --name STW5Z_s96 --cell rglru-H192-k4-c1536-g80 --layers 3 --hid 192 --epochs 8.0 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0 --kd 30 --mirror "" --odrop 0.04 --ema 0.995 --wd 0.015 --addvalid v1 --vrep 3 --teacher /dev/shm/tch/train_tchTQU.npy --seed 96 --evals 2 --outdir /workspace/cx/runs_x > logs/STW5Z_s96.log 2>&1 &
echo "STW5Z_START $(date -u +%FT%TZ)" >> logs/fb_status.txt
