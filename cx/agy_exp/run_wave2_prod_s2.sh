#!/bin/bash
set -e
cd /workspace/cx
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NT=4
export CX_EVAL_BS=16
PY=/workspace/cx_lit_dae_nov09_env/bin/python

rm -f /dev/shm/agy_r2/WAVE2_PROD_S2_DONE
echo "=== [WAVE 2 S2] WL3HZP_s{96,197,300} (subset_all + validx3, 7.0 ep, um_var=3, hzt=5,20) START $(date -u +%H:%M:%SZ) ==="

run_p() {
  local s=$1
  $PY -u /workspace/cx/agy_exp/train_wlob3.py \
    --name WL3HZP_s${s} --outdir /dev/shm/agy_r2 \
    --cell rglru-H192-k4-c1536 --layers 3 --hid 192 --s_hid 48 --inst_hid 128 \
    --um_var 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --odrop 0.06 --ema 0.995 \
    --epochs 7.0 --wd 0.025 --subset data/subset_all.npy --addvalid all --vrep 3 \
    --mirror exact --pmirror 0.5 --mirreg 1,2,3 --evals 1 --save_all_evals 0 --seed ${s} \
    > /dev/shm/agy_r2/WL3HZP_s${s}.log 2>&1 || \
  $PY -u /workspace/cx/agy_exp/train_wlob3.py \
    --name WL3HZP_s${s} --outdir /dev/shm/agy_r2 \
    --cell rglru-H192-k4-c1536 --layers 3 --hid 192 --s_hid 48 --inst_hid 128 \
    --um_var 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --odrop 0.06 --ema 0.995 \
    --epochs 7.0 --wd 0.025 --subset data/subset_all.npy --addvalid all --vrep 3 \
    --mirror exact --pmirror 0.5 --mirreg 1,2,3 --evals 1 --save_all_evals 0 --seed ${s} \
    > /dev/shm/agy_r2/WL3HZP_s${s}.log 2>&1
}

PIDS=()
for s in 96 197 300; do
  run_p ${s} &
  PIDS+=($!)
  echo "Launched WL3HZP_s${s} pid=$!"
  if [ "$s" != "300" ]; then sleep 35; fi
done

FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
[ "$FAIL" -eq 0 ] || { echo "WL3HZP FAILED"; exit 1; }
for s in 96 197 300; do
  [ -s /dev/shm/agy_r2/WL3HZP_s${s}.pt ] || { echo "Missing WL3HZP_s${s}.pt"; exit 1; }
done

touch /dev/shm/agy_r2/WAVE2_PROD_S2_DONE
echo "=== [WAVE 2 S2 DONE] WL3HZP_s{96,197,300} ready at $(date -u +%H:%M:%SZ) ==="
ls -lh /dev/shm/agy_r2/WL3HZP_s*.pt
