#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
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
SLOG=/dev/shm/agy_day/logs/step4ab.status

run_job() {
    local name="$1"; shift
    echo "[$(date -u +%H:%M:%S)] START $name" >> "$SLOG"
    "$PY" -u "$TR" --name "$name" "$@" > "/dev/shm/agy_day/logs/${name}.log" 2>&1
    echo "[$(date -u +%H:%M:%S)] DONE  $name (rc=$?)" >> "$SLOG"
}

echo "[$(date -u +%H:%M:%S)] WAITING FOR MAIN_Q_DONE" >> "$SLOG"
while [ ! -f /dev/shm/agy_day/MAIN_Q_DONE ]; do
    sleep 10
done

# Step 4A: Clean fit_r3 OOS SPC6 + SPG4_kd22 twins
run_job OOS_SPC6_r3_kd12_hz_s96_v6 \
  --outdir /dev/shm/agy_day/runs --subset "$FITR3" --teacher "$TCH" \
  --init /workspace/cx/agy_exp/runs/STW5C6N_s96.pt --cell rglru-H192-k4-c1536-g80 \
  --mirror "" --kd 12.0 --seed 96 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P1=$!

run_job OOS_SPG4_r3_kd22_hz_s197_v6 \
  --outdir /dev/shm/agy_day/runs --subset "$FITR3" --teacher "$TCH" \
  --init /workspace/cx/agy_exp/runs/STW5GCT4N_s197.pt --cell gla-H6-k8-d32-c1536-g60 \
  --mirror "" --kd 22.0 --seed 197 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P2=$!
wait $P1 $P2

echo "[$(date -u +%H:%M:%S)] START STEP4A INFER" >> "$SLOG"
"$PY" -u "$INF" --w15 0.35,0.00,0.18,0.68 \
  OOS_SPC6_r3_kd12_hz_s96_v6=/dev/shm/agy_day/runs/OOS_SPC6_r3_kd12_hz_s96_v6.pt \
  OOS_SPG4_r3_kd22_hz_s197_v6=/dev/shm/agy_day/runs/OOS_SPG4_r3_kd22_hz_s197_v6.pt \
  >> /dev/shm/agy_day/logs/infer_step4a.log 2>&1
"$PY" -u "$INF" --w15 0.0,0.0,0.0,0.0 \
  CALIB0_OOS_SPC6_r3_kd12_hz_s96_v6=/dev/shm/agy_day/runs/OOS_SPC6_r3_kd12_hz_s96_v6.pt \
  CALIB0_OOS_SPG4_r3_kd22_hz_s197_v6=/dev/shm/agy_day/runs/OOS_SPG4_r3_kd22_hz_s197_v6.pt \
  >> /dev/shm/agy_day/logs/infer_step4a.log 2>&1
touch /dev/shm/agy_day/STEP4A_DONE
echo "[$(date -u +%H:%M:%S)] DONE  STEP4A" >> "$SLOG"

# Step 4B: CT6-teacher production runs on all_r3 in parallel with s2 Pairs 5-6
run_job PROD_MC6_ct6_kd12_hz_r3_s96 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_archive/PW5CT6_s96.pt --cell rglru-H192-k4-c1536-g80 \
  --mirror exact --pmirror 0.5 --mirreg 1,2,3 --kd 12.0 --seed 96 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P1=$!

run_job PROD_MC6_ct6_kd12_hz_r3_s197 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_archive/PW5CT6_s96.pt --cell rglru-H192-k4-c1536-g80 \
  --mirror exact --pmirror 0.5 --mirreg 1,2,3 --kd 12.0 --seed 197 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P2=$!
wait $P1 $P2

run_job PROD_MC6_ct6_kd12_hz_r3_s300 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_archive/PW5CT6_s96.pt --cell rglru-H192-k4-c1536-g80 \
  --mirror exact --pmirror 0.5 --mirreg 1,2,3 --kd 12.0 --seed 300 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P1=$!

run_job PROD_G4s197_ct6_kd8_hz_r3_s197 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_archive/PW5GCT4_s197.pt --cell gla-H6-k8-d32-c1536-g60 \
  --mirror "" --kd 8.0 --seed 197 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P2=$!
wait $P1 $P2

"$PY" -u "$SOUP" /dev/shm/agy_day/prod_runs/PROD_MC6_ct6_kd12_hz_r3_soup3.pt \
  /dev/shm/agy_day/prod_runs/PROD_MC6_ct6_kd12_hz_r3_s96.pt \
  /dev/shm/agy_day/prod_runs/PROD_MC6_ct6_kd12_hz_r3_s197.pt \
  /dev/shm/agy_day/prod_runs/PROD_MC6_ct6_kd12_hz_r3_s300.pt \
  >> "$SLOG" 2>&1

touch /dev/shm/agy_day/STEP4B_DONE
echo "[$(date -u +%H:%M:%S)] ALL DONE" >> "$SLOG"
