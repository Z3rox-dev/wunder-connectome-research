#!/bin/bash
set -euo pipefail
export PATH="/venv/main/bin:$PATH"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export CX_EVAL_BS=16
export CX_NOPIN=1
export CX_FASTSCAN=1
cd /workspace/cx
PY=/venv/main/bin/python
OUT=/dev/shm/agy_runs
LOG=/workspace/cx/agy_exp/logs
mkdir -p "$OUT" "$LOG"

for SEED in 96 197; do
  echo "=== [main] START PW5GDCT_s${SEED} $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  $PY -u /workspace/cx/agy_exp/train_wlob8.py \
    --name "PW5GDCT_s${SEED}" --outdir "$OUT" --fe_ver 5 \
    --cell gdelta-H6-k8-d32-c1536-g40 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 \
    --epochs 8.0 --bs 16 --chunk 1000 --lr 0.001 --wd 0.015 --odrop 0.04 --ema 0.995 --dist 1.0 \
    --addvalid all --vrep 3 --subset data/subset_all.npy --teacher ct/train_tchCT.npy --kd 30.0 \
    --kdreg 1.0,0.75,0.75,2.0 --mirror "" --seed "$SEED" --evals 1 --save_all_evals 0 --graph 1 \
    > "$LOG/PW5GDCT_s${SEED}.log" 2>&1

  echo "=== [main] START PW5GDCTF_s${SEED} $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  $PY -u /workspace/cx/agy_exp/train_wlob8.py \
    --name "PW5GDCTF_s${SEED}" --outdir "$OUT" --fe_ver 5 \
    --cell gdelta-H6-k8-d32-c1536-g40 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 \
    --epochs 3.0 --bs 16 --chunk 1000 --lr 0.0002 --wd 0.01 --odrop 0.03 --ema 0.98 --dist 1.0 \
    --addvalid v1 --vrep 1 --validonly all --teacher ct/train_tchCTF.npy --kd 30.0 \
    --kdreg 1.0,0.75,0.75,2.0 --mirror "" --init "$OUT/PW5GDCT_s${SEED}.pt" \
    --seed "$SEED" --evals 1 --save_all_evals 0 --graph 1 \
    > "$LOG/PW5GDCTF_s${SEED}.log" 2>&1

  rm -f "$OUT/PW5GDCT_s${SEED}.pt"
  echo "=== [main] DONE PW5GDCTF_s${SEED} $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
done
