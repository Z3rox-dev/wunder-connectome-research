#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd /workspace/cx
PY=/venv/main/bin/python
TR=/workspace/cx/agy_exp/train_wlob5_spec.py
OUT=/dev/shm/agy_day/prod7
LOG=/dev/shm/agy_day/logs
STAT="$LOG/prod2a_main.status"
mkdir -p "$OUT"
: > "$STAT"

COMMON="--outdir $OUT --validonly all --addvalid all --vrep 1 --vrep_scale 1 --bs 16 --chunk 1000 --wd 0.01 --hz 5 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --odrop 0.03 --ema 0.985 --kd 60.0 --kdreg 0.5,0.75,0.75,1.5 --teacher /dev/shm/agy_day/tch/train_tchCT7XF.npy --evals 1"

run_one() {
  local name="$1"; shift
  echo "[$(date -u +%H:%M:%S)] START $name" >> "$STAT"
  "$PY" -u "$TR" --name "$name" $COMMON "$@" > "$LOG/${name}.log" 2>&1
  echo "[$(date -u +%H:%M:%S)] DONE  $name (rc=$?)" >> "$STAT"
}

run_one PROD7_F_C6_s96  --epochs 2.5 --lr 0.0003 --init /workspace/cx/agy_exp/runs/PW5CT6_s96.pt  --cell rglru-H192-k4-c1536-g80 --seed 96  &
P1=$!
run_one PROD7_F_C4_s300 --epochs 2.5 --lr 0.0003 --init /workspace/cx/agy_exp/runs/PW5CT4_s300.pt --cell rglru-H192-k4-c1536-g60 --seed 300 &
P2=$!
wait $P1 $P2

run_one PROD7_F_G6_s197 --epochs 2.5 --lr 0.0003 --init /workspace/cx/agy_exp/runs/PW5GCT6_s197.pt --cell gla-H6-k8-d32-c1536-g60 --seed 197 &
P1=$!
run_one PROD7_F_G4_s197 --epochs 2.5 --lr 0.0003 --init /workspace/cx/agy_exp/runs/PW5GCT4_s197.pt --cell gla-H6-k8-d32-c1536-g60 --seed 197 &
P2=$!
wait $P1 $P2

run_one PROD7_F_MC6_s197 --epochs 1.5 --lr 0.0002 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --init /workspace/cx/agy_exp/runs/PW5CT6MF_s197.pt --cell rglru-H192-k4-c1536-g80 --seed 197 &
P1=$!
run_one PROD7_F_MC4_s96  --epochs 1.5 --lr 0.0002 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --init /workspace/cx/agy_exp/runs/PW5CT4MF_s96.pt  --cell rglru-H192-k4-c1536-g80 --seed 96  &
P2=$!
wait $P1 $P2

scp -P 35988 "$OUT/PROD7_F_G4_s197.pt" "$OUT/PROD7_F_MC6_s197.pt" "$OUT/PROD7_F_C6_s96.pt" root@3.87.100.167:/dev/shm/agy_day/prod7/
echo "[$(date -u +%H:%M:%S)] ALL DONE" >> "$STAT"
ls -lh "$OUT"/PROD7_F_*.pt
