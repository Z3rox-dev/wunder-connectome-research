#!/bin/bash
set -euo pipefail
export TMPDIR=/dev/shm/agy_day/tmp
export PYTHONUNBUFFERED=1
mkdir -p /dev/shm/agy_day/{prod_runs,logs,tmp}
cd /workspace/cx
PY=/workspace/cx_lit_dae_nov09_env/bin/python
TR=/workspace/cx/agy_exp/train_wlob5_spec.py
SOUP=/workspace/cx/agy_exp/soup_wlob5.py
TCH=/dev/shm/agy_v5/tch/train_tchSPEC_PROD.npy
ALLR3=/dev/shm/agy_v5/tch/all_r3.npy

run_job() {
    local name="$1"; shift
    echo "[$(date -u +%H:%M:%S)] START $name" >> /dev/shm/agy_day/logs/s2_q.status
    "$PY" -u "$TR" --name "$name" "$@" > "/dev/shm/agy_day/logs/${name}.log" 2>&1
    echo "[$(date -u +%H:%M:%S)] DONE  $name (rc=$?)" >> /dev/shm/agy_day/logs/s2_q.status
}

# Pair 1: PROD_G6_kd10_hz_r3 s96 + s197
run_job PROD_G6_kd10_hz_r3_s96 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_cks/PW5GCT6_s197.pt --cell gla-H6-k8-d32-c1536-g60 \
  --kd 10.0 --seed 96 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P1=$!

run_job PROD_G6_kd10_hz_r3_s197 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_cks/PW5GCT6_s197.pt --cell gla-H6-k8-d32-c1536-g60 \
  --kd 10.0 --seed 197 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P2=$!
wait $P1 $P2

# Pair 2: PROD_G6 s300 + PROD_G4s96 s96
run_job PROD_G6_kd10_hz_r3_s300 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_cks/PW5GCT6_s197.pt --cell gla-H6-k8-d32-c1536-g60 \
  --kd 10.0 --seed 300 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P1=$!

run_job PROD_G4s96_kd11_hz_r3_s96 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_cks/PW5GCT4_s96.pt --cell gla-H6-k8-d32-c1536-g40 \
  --kd 11.0 --seed 96 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P2=$!
wait $P1 $P2

"$PY" -u "$SOUP" /dev/shm/agy_day/prod_runs/PROD_G6_kd10_hz_r3_soup3.pt \
  /dev/shm/agy_day/prod_runs/PROD_G6_kd10_hz_r3_s96.pt \
  /dev/shm/agy_day/prod_runs/PROD_G6_kd10_hz_r3_s197.pt \
  /dev/shm/agy_day/prod_runs/PROD_G6_kd10_hz_r3_s300.pt \
  >> /dev/shm/agy_day/logs/s2_q.status 2>&1

# Pair 3: PROD_G4s96 s197 + s300
run_job PROD_G4s96_kd11_hz_r3_s197 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_cks/PW5GCT4_s96.pt --cell gla-H6-k8-d32-c1536-g40 \
  --kd 11.0 --seed 197 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P1=$!

run_job PROD_G4s96_kd11_hz_r3_s300 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_cks/PW5GCT4_s96.pt --cell gla-H6-k8-d32-c1536-g40 \
  --kd 11.0 --seed 300 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P2=$!
wait $P1 $P2

"$PY" -u "$SOUP" /dev/shm/agy_day/prod_runs/PROD_G4s96_kd11_hz_r3_soup3.pt \
  /dev/shm/agy_day/prod_runs/PROD_G4s96_kd11_hz_r3_s96.pt \
  /dev/shm/agy_day/prod_runs/PROD_G4s96_kd11_hz_r3_s197.pt \
  /dev/shm/agy_day/prod_runs/PROD_G4s96_kd11_hz_r3_s300.pt \
  >> /dev/shm/agy_day/logs/s2_q.status 2>&1

# Pair 4: PROD_MC6_kd12_hz_r3 s96 + s197
run_job PROD_MC6_kd12_hz_r3_s96 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_cks/PW5CT6_s96.pt --cell rglru-H192-k4-c1536-g80 \
  --mirror exact --pmirror 0.5 --mirreg 1,2,3 --kd 12.0 --seed 96 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P1=$!

run_job PROD_MC6_kd12_hz_r3_s197 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_cks/PW5CT6_s96.pt --cell rglru-H192-k4-c1536-g80 \
  --mirror exact --pmirror 0.5 --mirreg 1,2,3 --kd 12.0 --seed 197 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P2=$!
wait $P1 $P2

# Pair 5: PROD_MC6 s300 + PROD_G4s197_kd8 s96
run_job PROD_MC6_kd12_hz_r3_s300 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_cks/PW5CT6_s96.pt --cell rglru-H192-k4-c1536-g80 \
  --mirror exact --pmirror 0.5 --mirreg 1,2,3 --kd 12.0 --seed 300 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P1=$!

run_job PROD_G4s197_kd8_hz_r3_s96 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_cks/PW5GCT4_s197.pt --cell gla-H6-k8-d32-c1536-g60 \
  --kd 8.0 --seed 96 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P2=$!
wait $P1 $P2

"$PY" -u "$SOUP" /dev/shm/agy_day/prod_runs/PROD_MC6_kd12_hz_r3_soup3.pt \
  /dev/shm/agy_day/prod_runs/PROD_MC6_kd12_hz_r3_s96.pt \
  /dev/shm/agy_day/prod_runs/PROD_MC6_kd12_hz_r3_s197.pt \
  /dev/shm/agy_day/prod_runs/PROD_MC6_kd12_hz_r3_s300.pt \
  >> /dev/shm/agy_day/logs/s2_q.status 2>&1

# Pair 6: PROD_G4s197_kd8 s197 + s300
run_job PROD_G4s197_kd8_hz_r3_s197 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_cks/PW5GCT4_s197.pt --cell gla-H6-k8-d32-c1536-g60 \
  --kd 8.0 --seed 197 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P1=$!

run_job PROD_G4s197_kd8_hz_r3_s300 \
  --outdir /dev/shm/agy_day/prod_runs --subset "$ALLR3" --teacher "$TCH" \
  --init /dev/shm/agy_cks/PW5GCT4_s197.pt --cell gla-H6-k8-d32-c1536-g60 \
  --kd 8.0 --seed 300 \
  --odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 \
  --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 \
  --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1 &
P2=$!
wait $P1 $P2

"$PY" -u "$SOUP" /dev/shm/agy_day/prod_runs/PROD_G4s197_kd8_hz_r3_soup3.pt \
  /dev/shm/agy_day/prod_runs/PROD_G4s197_kd8_hz_r3_s96.pt \
  /dev/shm/agy_day/prod_runs/PROD_G4s197_kd8_hz_r3_s197.pt \
  /dev/shm/agy_day/prod_runs/PROD_G4s197_kd8_hz_r3_s300.pt \
  >> /dev/shm/agy_day/logs/s2_q.status 2>&1

touch /dev/shm/agy_day/S2_Q_DONE
echo "[$(date -u +%H:%M:%S)] ALL DONE" >> /dev/shm/agy_day/logs/s2_q.status
