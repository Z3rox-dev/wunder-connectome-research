#!/bin/bash
# fit-only student (recipe of STW5N_s96, seed 96) of teacher C7 = 0.3 CT2 + 0.7 W5 (mean of the production labels-only WL5P_s96 / WL5P_s197, one view) on every row and regime:
# fourth point of the teacher curve CT2 (no WL5) / CT3 (0.4-0.6 on fresh rows) / CT4 (agy, RG + GLA, 2 views) / C7.
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_ctn.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
# teacher already written at 01:01 UTC
[ -e /workspace/tch_oof/valid_tchC7.npy ] || ln -s /dev/shm/tch/valid_tchCT2.npy /workspace/tch_oof/valid_tchC7.npy
B="--cell rglru-H192-k4-c1536-g80 --layers 3 --hid 192 --epochs 8.0 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0 --mirror \"\" --odrop 0.04 --ema 0.995 --wd 0.015 --seed 96 --evals 1 --outdir /workspace/cx/runs_x --kd 30 --addvalid \"\" --vrep 0"
n=STW5C7N_s96
# guard removed: exactly two trainings are running (checked by hand)
eval "$PY -u agy_exp/train_wlob5.py --name $n $B --teacher /workspace/tch_oof/train_tchC7.npy" > logs/$n.log 2>&1
if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "CTN_OK $n"; else st "CTN_FAIL $n"; fi
