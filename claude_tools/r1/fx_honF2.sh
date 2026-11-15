#!/bin/bash
# honest F step, second replica: as fx_honF.sh but the F teacher on the V1 rows is CLEAN (solo-train labels-only nets, valid_tchHF.npy) like the cross-fitted F teacher of production.
# Runs after the queue (fx_queue3.sh) has finished its F steps: never a fourth training.
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
PY=/venv/main/bin/python
until grep -q "Q3_FCT4_END" logs/fx_queue3.log; do sleep 20; done
while [ "$(ps -eo args | grep -E '^/venv/main/bin/python (-u )?(agy_exp/train_wlob5.py|train.py) --name' | wc -l)" -ge 3 ]; do sleep 20; done
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
$PY -u agy_exp/train_wlob5.py --name STW5TF2_s96 --outdir /workspace/cx/runs_x --cell rglru-H192-k4-c1536-g80 $W5 --mirror "" --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly v1 --teacher /workspace/tch_oof/train_tchHF.npy --init runs_h/STW5T_s96.pt --seed 96 --evals 1 > logs/STW5TF2_s96.log 2>&1
grep -q "^DONE" logs/STW5TF2_s96.log || { echo HONF2_FAIL >> logs/fx_honF2.log; exit 1; }
$PY fx_infer_hold.py STW5TF2_s96=runs_x/STW5TF2_s96.pt >> logs/fx_honF2.log 2>&1
$PY infer_w5.py STW5TF2_s96 runs_x/STW5TF2_s96.pt amp >> logs/fx_honF2.log 2>&1
./fx_two.sh STW5T_s96 STW5TF_s96 STW5TF2_s96 >> logs/fx_honF2.log 2>&1
echo HONF2_DONE >> logs/fx_honF2.log
