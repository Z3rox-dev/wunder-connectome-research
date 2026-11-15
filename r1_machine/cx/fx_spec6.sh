#!/bin/bash
# r3 strong specialist (twin, from STW5C6N_s96, 4 epochs, seed 96): one-knob variants against SPC6_r3b.  Three fixed lanes (never more than 3 trainings), started only after the fx_spec5 queue has finished.
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
for i in $(seq 1 240); do grep -q "SPEC5_DONE" $LOG && break; sleep 20; done
T6=/workspace/tch_oof/ct6/train_tchCT6.npy; RG=rglru-H192-k4-c1536-g80
# args: NAME KD ODROP WD LR EMA
ft() { n=$1
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $RG --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd $2 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0 --mirror "" --odrop $3 --ema $6 --epochs 4.0 --lr $5 --wd $4 --addvalid "" --vrep 0 --subset data/fit_r3.npy --teacher $T6 --init runs_x/STW5C6N_s96.pt --seed 96 --evals 1 > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
st SPEC6_START
( ft SPV_kd15 15 0.03 0.01 0.0004 0.98; ft SPV_od0 30 0.0 0.01 0.0004 0.98; ft SPV_ema995 30 0.03 0.01 0.0004 0.995 ) &
sleep 40
( ft SPV_kd60 60 0.03 0.01 0.0004 0.98; ft SPV_od08 30 0.08 0.01 0.0004 0.98 ) &
sleep 40
( ft SPV_wd05 30 0.03 0.05 0.0004 0.98; ft SPV_lr8 30 0.03 0.01 0.0008 0.98 ) &
wait
st SPEC6_DONE
