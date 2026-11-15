#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
rm -f /dev/shm/agy_day/S2_STEP2C_DONE
cd /workspace/cx
PY=/workspace/cx_lit_dae_nov09_env/bin/python
TR=/workspace/cx/agy_exp/train_wlob5_spec.py
SOUP=/workspace/cx/agy_exp/soup_wlob5.py
OUT=/dev/shm/agy_day/oos
LOG=/dev/shm/agy_day/logs
STAT="$LOG/step2c_s2.status"
: > "$STAT"

COMMON="--outdir $OUT --addvalid v1 --vrep 2 --vrep_scale 1 --bs 16 --chunk 1000 --lr 0.00035 --wd 0.01 --hz 5 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --odrop 0.03 --ema 0.98 --teacher /dev/shm/agy_day/tch/train_tchFIT7.npy --evals 1 --kd 500.0 --kdreg 1.0,1.0,1.0,2.0"

run_one() {
  local vreg="$1" name="$2"; shift 2
  echo "[$(date -u +%H:%M:%S)] START $name" >> "$STAT"
  CX_VREG="$vreg" "$PY" -u "$TR" --name "$name" $COMMON "$@" > "$LOG/${name}.log" 2>&1
  echo "[$(date -u +%H:%M:%S)] DONE  $name (rc=$?)" >> "$STAT"
}

run_pair_soup() {
  local vreg="$1" base="$2" s1="$3" s2="$4"; shift 4
  run_one "$vreg" "${base}_s${s1}" --seed "$s1" "$@" &
  local P1=$!
  run_one "$vreg" "${base}_s${s2}" --seed "$s2" "$@" &
  local P2=$!
  wait $P1 $P2
  "$PY" -u "$SOUP" "$OUT/${base}_soup2.pt" "$OUT/${base}_s${s1}.pt" "$OUT/${base}_s${s2}.pt" >> "$STAT" 2>&1
  rm -f "$OUT/${base}_s${s1}.pt" "$OUT/${base}_s${s2}.pt"
}

run_one 3 OOS7_GLA_k500e11_r3_s197 --seed 197 --eval_reg 3 --epochs 5.5 --subset /dev/shm/agy_v5/tch/fit_r3.npy --init "$OUT/OOS7_GLA_k500_r3_soup2.pt" --cell gla-H6-k8-d32-c1536-g60 &
P1=$!
run_one 3 OOS7_RGM_k500e10_r3_s96 --seed 96 --eval_reg 3 --epochs 5.0 --subset /dev/shm/agy_v5/tch/fit_r3.npy --init "$OUT/OOS7_RGM_k500_r3_soup2.pt" --cell rglru-H192-k4-c1536-g80 --mirror exact --pmirror 0.5 --mirreg 1,2,3 &
P2=$!
wait $P1 $P2

run_pair_soup 0 OOS7_C6_k500e12_r0 96 197 --eval_reg 0 --epochs 6.0 --subset /dev/shm/agy_spec/tch/fit_r0.npy --init "$OUT/OOS7_C6_k500_r0_soup2.pt" --cell rglru-H192-k4-c1536-g80

echo "[$(date -u +%H:%M:%S)] ALL DONE" >> "$STAT"
ls -lh "$OUT"/OOS7_GLA_k500e11_r3_s197.pt "$OUT"/OOS7_RGM_k500e10_r3_s96.pt "$OUT"/OOS7_C6_k500e12_r0_soup2.pt
touch /dev/shm/agy_day/S2_STEP2C_DONE
