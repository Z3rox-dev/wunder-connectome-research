#!/bin/bash
# CT3 Orthogonal GLAv5 Label Members (V1 split) on main:
#   Run ONLY on freed GPU slots (never >3 total jobs on main!).
#   Usage: ./run_main_ct3_v1.sh <96|197>
set -e
SEED=${1:-96}
cd /workspace/cx
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NT=4
export CX_EVAL_BS=16
export CX_NOPIN=1
export CX_FASTSCAN=1

PY=/venv/main/bin/python
OUT=/workspace/cx/agy_exp/runs
LOG=/workspace/cx/agy_exp/logs

if [ "$SEED" = "96" ]; then
  CELL="gla-H6-k8-d32-c1536-g40"
elif [ "$SEED" = "197" ]; then
  CELL="gla-H6-k8-d32-c1536-g60"
else
  CELL="gla-H6-k8-d32-c1536-g80"
fi

NM="WL5GV1_s${SEED}"
W5_MEM="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --epochs 7.0 --kd 0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --addvalid v1 --vrep 3 --subset data/subset_all.npy --evals 1 --save_all_evals 0"

for try in 1 2; do
  if grep -q "^DONE" "$LOG/${NM}.log" 2>/dev/null && [ -s "$OUT/${NM}.pt" ]; then
    echo "[SKIP] ${NM} already DONE"
    exit 0
  fi
  echo "[START] ${NM} (${CELL}) try=${try} $(date -u +%FT%TZ)"
  $PY -u agy_exp/train_wlob5.py --name "$NM" --outdir "$OUT" --cell "$CELL" $W5_MEM --seed "$SEED" > "$LOG/${NM}.log" 2>&1 || true
  if grep -q "^DONE" "$LOG/${NM}.log" 2>/dev/null && [ -s "$OUT/${NM}.pt" ]; then
    echo "[DONE] ${NM} $(date -u +%FT%TZ)"
    exit 0
  fi
done
exit 1
