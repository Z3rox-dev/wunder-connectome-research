#!/bin/bash
set -e
MODE=${1:-oop}
cd /workspace/cx
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export CX_EVAL_BS=16
export CX_FASTSCAN=1

PY=/venv/main/bin/python
OUT=/workspace/cx/agy_exp/runs
LOG=/workspace/cx/agy_exp/logs

if [ "$MODE" = "oop" ]; then
  $PY -u /workspace/cx/agy_exp/train_wlob7.py \
    --name WLOB7ST_s300 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g40 --hzt 4,16,64,256 \
    --epochs 7.0 --addvalid "" --kd 0 \
    --mirror exact --mirreg 1,2,3 --seed 300 --evals 4 --graph 1 \
    > "$LOG/WLOB7ST_s300.log" 2>&1
elif [ "$MODE" = "oop_eval" ]; then
  $PY -u /workspace/cx/agy_exp/eval_wlob7_gate.py --mode oop --bs 24 \
    > "$LOG/eval_wlob7_oop.log" 2>&1
elif [ "$MODE" = "v2_eval" ]; then
  $PY -u /workspace/cx/agy_exp/eval_wlob7_gate.py --mode v2 --bs 24 \
    > "$LOG/eval_wlob7_v2.log" 2>&1
fi
