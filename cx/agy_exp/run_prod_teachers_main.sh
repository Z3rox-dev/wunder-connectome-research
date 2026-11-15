#!/bin/bash
set -e
cd /workspace/cx
export TORCH_NT=6
export CX_EVAL_BS=16
PIDS=()
for s in 96 197; do
  /venv/main/bin/python3 -u /workspace/cx/agy_exp/train_wlob2.py \
    --name LWLOB2R_s${s} --outdir /workspace/cx/agy_exp/runs \
    --cell rglru-H192-k4 --layers 3 --hid 192 --s_hid 48 --inst_hid 128 \
    --um_var 3 --odrop 0.06 --ema 0.995 --epochs 8.5 --wd 0.025 \
    --addvalid all --vrep 3 --subset data/subset_all.npy \
    --mirror exact --pmirror 0.5 --mirreg 1,2,3 --evals 2 --seed ${s} \
    > /workspace/cx/agy_exp/logs/LWLOB2R_s${s}.log 2>&1 &
  PIDS+=($!)
  echo "Launched LWLOB2R_s${s} pid=$!"
  sleep 35
done

/venv/main/bin/python3 -u /workspace/cx/agy_exp/train_wlob2.py \
  --name LWLOB2M_s96 --outdir /workspace/cx/agy_exp/runs \
  --cell mingru-H224-k4-c512 --layers 2 --hid 192 --s_hid 48 --inst_hid 128 \
  --um_var 3 --odrop 0.06 --ema 0.995 --epochs 8.5 --wd 0.025 \
  --addvalid all --vrep 3 --subset data/subset_all.npy \
  --mirror exact --pmirror 0.5 --mirreg 1,2,3 --evals 2 --seed 96 \
  > /workspace/cx/agy_exp/logs/LWLOB2M_s96.log 2>&1 &
PIDS+=($!)
echo "Launched LWLOB2M_s96 pid=$!"

FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
echo "ALL FULL-DATA LWLOB2 TEACHERS FINISHED ON MAIN (FAIL=$FAIL) at $(date -u +%H:%M:%SZ)"
ls -lh /workspace/cx/agy_exp/runs/LWLOB2*.pt
