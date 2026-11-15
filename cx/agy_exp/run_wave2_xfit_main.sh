#!/bin/bash
set -e
cd /workspace/cx
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NT=4
export CX_EVAL_BS=16
PY=/venv/main/bin/python3
SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=no -p 35988"
S2="root@3.87.100.167"

rm -f /workspace/cx/agy_exp/logs/WAVE2_V1_MAIN_DONE /workspace/cx/agy_exp/logs/WAVE2_V2_MAIN_DONE

echo "=== [PHASE A] WL3HZV1_s{96,197,300} (subset_all + V1x3, 7.0 ep, um_var=3, hzt=5,20) START $(date -u +%H:%M:%SZ) ==="
run_v1() {
  local s=$1
  $PY -u /workspace/cx/agy_exp/train_wlob3.py \
    --name WL3HZV1_s${s} --outdir /workspace/cx/agy_exp/runs \
    --cell rglru-H192-k4-c1536 --layers 3 --hid 192 --s_hid 48 --inst_hid 128 \
    --um_var 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --odrop 0.06 --ema 0.995 \
    --epochs 7.0 --wd 0.025 --subset data/subset_all.npy --addvalid v1 --vrep 3 \
    --mirror exact --pmirror 0.5 --mirreg 1,2,3 --evals 2 --save_all_evals 0 --seed ${s} \
    > /workspace/cx/agy_exp/logs/WL3HZV1_s${s}.log 2>&1 || \
  $PY -u /workspace/cx/agy_exp/train_wlob3.py \
    --name WL3HZV1_s${s} --outdir /workspace/cx/agy_exp/runs \
    --cell rglru-H192-k4-c1536 --layers 3 --hid 192 --s_hid 48 --inst_hid 128 \
    --um_var 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --odrop 0.06 --ema 0.995 \
    --epochs 7.0 --wd 0.025 --subset data/subset_all.npy --addvalid v1 --vrep 3 \
    --mirror exact --pmirror 0.5 --mirreg 1,2,3 --evals 2 --save_all_evals 0 --seed ${s} \
    > /workspace/cx/agy_exp/logs/WL3HZV1_s${s}.log 2>&1
}

PIDS=()
for s in 96 197 300; do
  run_v1 ${s} &
  PIDS+=($!)
  echo "Launched WL3HZV1_s${s} pid=$!"
  if [ "$s" != "300" ]; then sleep 35; fi
done

FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
[ "$FAIL" -eq 0 ] || { echo "WL3HZV1 FAILED"; exit 1; }
for s in 96 197 300; do
  [ -s /workspace/cx/agy_exp/runs/WL3HZV1_s${s}.pt ] || { echo "Missing WL3HZV1_s${s}.pt"; exit 1; }
done

for t in 1 2 3 4; do
  scp $SSH_OPTS /workspace/cx/agy_exp/runs/WL3HZV1_s96.pt /workspace/cx/agy_exp/runs/WL3HZV1_s197.pt /workspace/cx/agy_exp/runs/WL3HZV1_s300.pt ${S2}:/dev/shm/agy_r2/ && break
  sleep 10
done
touch /workspace/cx/agy_exp/logs/WAVE2_V1_MAIN_DONE
echo "=== [PHASE A DONE] WL3HZV1 shipped to s2 at $(date -u +%H:%M:%SZ) ==="

echo "=== [PHASE B] WL3HZV2_s{96,197,300} (subset_all + V2x3, 7.0 ep, um_var=3, hzt=5,20) START $(date -u +%H:%M:%SZ) ==="
run_v2() {
  local s=$1
  $PY -u /workspace/cx/agy_exp/train_wlob3.py \
    --name WL3HZV2_s${s} --outdir /workspace/cx/agy_exp/runs \
    --cell rglru-H192-k4-c1536 --layers 3 --hid 192 --s_hid 48 --inst_hid 128 \
    --um_var 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --odrop 0.06 --ema 0.995 \
    --epochs 7.0 --wd 0.025 --subset data/subset_all.npy --addvalid v2 --vrep 3 \
    --mirror exact --pmirror 0.5 --mirreg 1,2,3 --evals 1 --save_all_evals 0 --seed ${s} \
    > /workspace/cx/agy_exp/logs/WL3HZV2_s${s}.log 2>&1 || \
  $PY -u /workspace/cx/agy_exp/train_wlob3.py \
    --name WL3HZV2_s${s} --outdir /workspace/cx/agy_exp/runs \
    --cell rglru-H192-k4-c1536 --layers 3 --hid 192 --s_hid 48 --inst_hid 128 \
    --um_var 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --odrop 0.06 --ema 0.995 \
    --epochs 7.0 --wd 0.025 --subset data/subset_all.npy --addvalid v2 --vrep 3 \
    --mirror exact --pmirror 0.5 --mirreg 1,2,3 --evals 1 --save_all_evals 0 --seed ${s} \
    > /workspace/cx/agy_exp/logs/WL3HZV2_s${s}.log 2>&1
}

PIDS=()
for s in 96 197 300; do
  run_v2 ${s} &
  PIDS+=($!)
  echo "Launched WL3HZV2_s${s} pid=$!"
  if [ "$s" != "300" ]; then sleep 35; fi
done

FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
[ "$FAIL" -eq 0 ] || { echo "WL3HZV2 FAILED"; exit 1; }
for s in 96 197 300; do
  [ -s /workspace/cx/agy_exp/runs/WL3HZV2_s${s}.pt ] || { echo "Missing WL3HZV2_s${s}.pt"; exit 1; }
done

for t in 1 2 3 4; do
  scp $SSH_OPTS /workspace/cx/agy_exp/runs/WL3HZV2_s96.pt /workspace/cx/agy_exp/runs/WL3HZV2_s197.pt /workspace/cx/agy_exp/runs/WL3HZV2_s300.pt ${S2}:/dev/shm/agy_r2/ && break
  sleep 10
done
touch /workspace/cx/agy_exp/logs/WAVE2_V2_MAIN_DONE
echo "=== [PHASE B DONE] WL3HZV2 shipped to s2 at $(date -u +%H:%M:%SZ) ==="
