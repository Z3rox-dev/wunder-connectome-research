#!/bin/bash
set -euo pipefail
export TMPDIR=/dev/shm/agy_day/tmp
export PYTHONUNBUFFERED=1
mkdir -p /dev/shm/agy_day/{runs,prod_runs,logs,tmp}
cd /workspace/cx
PY=/venv/main/bin/python
TR=/workspace/cx/agy_exp/train_wlob5_spec.py
INF=/dev/shm/agy_spec/infer_oos_spec.py
SOUP=/workspace/cx/agy_exp/soup_wlob5.py
TCH=/dev/shm/agy_v5/tch/train_tchCT6.npy
FITR3=/dev/shm/agy_spec/tch/fit_r3.npy
ALLR3=/dev/shm/agy_spec/tch/all_r3.npy

run_job() {
    local name="$1"; shift
    echo "[$(date -u +%H:%M:%S)] START $name" >> /dev/shm/agy_day/logs/main_q.status
    "$PY" -u "$TR" --name "$name" "$@" > "/dev/shm/agy_day/logs/${name}.log" 2>&1
    echo "[$(date -u +%H:%M:%S)] DONE  $name (rc=$?)" >> /dev/shm/agy_day/logs/main_q.status
}

COMMON="--odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid  --vrep 0 --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1"

# Wave A: Clean OOS fit_r3 mirrored RG + hazard + kd12
run_job OOS_MC6_hz_kd12_r3_s96 \
  --outdir /dev/shm/agy_day/runs --subset "$FITR3" --teacher "$TCH" \
  --init /workspace/cx/agy_exp/runs/STW5C6N_s96.pt --cell rglru-H192-k4-c1536-g80 \
  --mirror exact --pmirror 0.5 --mirreg 1,2,3 --kd 12.0 --seed 96 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P1=$!

run_job OOS_MC4_hz_kd12_r3_s96 \
  --outdir /dev/shm/agy_day/runs --subset "$FITR3" --teacher "$TCH" \
  --init /dev/shm/agy_spec/r1_cks/STW5CT4MN_s96.pt --cell rglru-H192-k4-c1536-g80 \
  --mirror exact --pmirror 0.5 --mirreg 1,2,3 --kd 12.0 --seed 96 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P2=$!
wait $P1 $P2

# Wave B: Clean OOS fit_r3 GLA + hazard kd=10 and kd=7.5
run_job OOS_G4_hz_kd10_r3_s197 \
  --outdir /dev/shm/agy_day/runs --subset "$FITR3" --teacher "$TCH" \
  --init /workspace/cx/agy_exp/runs/STW5GCT4N_s197.pt --cell gla-H6-k8-d32-c1536-g60 \
  --kd 10.0 --seed 197 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P1=$!

run_job OOS_G4_hz_kd7_r3_s300 \
  --outdir /dev/shm/agy_day/runs --subset "$FITR3" --teacher "$TCH" \
  --init /workspace/cx/agy_exp/runs/STW5GCT4N_s197.pt --cell gla-H6-k8-d32-c1536-g60 \
  --kd 7.5 --seed 300 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P2=$!
wait $P1 $P2

echo "[$(date -u +%H:%M:%S)] START OOS INFER" >> /dev/shm/agy_day/logs/main_q.status
"$PY" -u "$INF" --w15 0.35,0.00,0.18,0.68 \
  OOS_MC6_hz_kd12_r3_s96=/dev/shm/agy_day/runs/OOS_MC6_hz_kd12_r3_s96.pt \
  OOS_MC4_hz_kd12_r3_s96=/dev/shm/agy_day/runs/OOS_MC4_hz_kd12_r3_s96.pt \
  OOS_G4_hz_kd10_r3_s197=/dev/shm/agy_day/runs/OOS_G4_hz_kd10_r3_s197.pt \
  OOS_G4_hz_kd7_r3_s300=/dev/shm/agy_day/runs/OOS_G4_hz_kd7_r3_s300.pt \
  > /dev/shm/agy_day/logs/infer_oos_main.log 2>&1
touch /dev/shm/agy_day/OOS_MAIN_DONE
echo "[$(date -u +%H:%M:%S)] DONE  OOS INFER" >> /dev/shm/agy_day/logs/main_q.status

# Wave C: Production 3-seed soup from PW5CT4_s300.pt (rglru-H192-k4-c1536-g60)
run_job PROD_C4s300_kd12_hz_r3_s96 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_archive/PW5CT4_s300.pt --cell rglru-H192-k4-c1536-g60 \
  --kd 12.0 --seed 96 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P1=$!

run_job PROD_C4s300_kd12_hz_r3_s197 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_archive/PW5CT4_s300.pt --cell rglru-H192-k4-c1536-g60 \
  --kd 12.0 --seed 197 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P2=$!
wait $P1 $P2

run_job PROD_C4s300_kd12_hz_r3_s300 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_archive/PW5CT4_s300.pt --cell rglru-H192-k4-c1536-g60 \
  --kd 12.0 --seed 300 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1

"$PY" -u "$SOUP" /dev/shm/agy_day/prod_runs/PROD_C4s300_kd12_hz_r3_soup3.pt \
  /dev/shm/agy_day/prod_runs/PROD_C4s300_kd12_hz_r3_s96.pt \
  /dev/shm/agy_day/prod_runs/PROD_C4s300_kd12_hz_r3_s197.pt \
  /dev/shm/agy_day/prod_runs/PROD_C4s300_kd12_hz_r3_s300.pt \
  >> /dev/shm/agy_day/logs/main_q.status 2>&1

touch /dev/shm/agy_day/MAIN_Q_DONE
echo "[$(date -u +%H:%M:%S)] ALL DONE" >> /dev/shm/agy_day/logs/main_q.status
