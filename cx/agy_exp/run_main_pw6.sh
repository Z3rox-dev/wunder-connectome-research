#!/bin/bash
set -e
MODE=${1:-m96}
cd /workspace/cx
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export CX_EVAL_BS=16
PY=/venv/main/bin/python
OUT=/workspace/cx/agy_exp/runs
LOG=/workspace/cx/agy_exp/logs

if [ "$MODE" = "m96" ]; then
  $PY -u /workspace/cx/agy_exp/train_wlob6.py \
    --name PW6CTM_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 --hzt 4,16,64,256 \
    --epochs 8.0 --bs 16 --chunk 1000 --lr 1e-3 --wd 0.015 --odrop 0.04 --ema 0.995 \
    --addvalid all --vrep 3 --subset data/subset_all.npy \
    --teacher ct/train_tchCT.npy --kd 30 --kdreg 1.0,0.75,0.75,2.0 \
    --mirror exact --pmirror 0.5 --mirreg 1,2,3 --seed 96 --evals 1 --graph 1 \
    > "$LOG/PW6CTM_s96.log" 2>&1

  $PY -u /workspace/cx/agy_exp/train_wlob6.py \
    --name PW6CTMF_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 --hzt 4,16,64,256 \
    --epochs 3.0 --bs 16 --chunk 1000 --lr 2e-4 --wd 0.01 --odrop 0.03 --ema 0.98 \
    --validonly all --vrep 1 \
    --teacher ct/train_tchCTF.npy --kd 30 --kdreg 1.0,0.75,0.75,2.0 \
    --mirror exact --pmirror 0.5 --mirreg 1,2,3 --init "$OUT/PW6CTM_s96.pt" \
    --seed 96 --evals 1 --graph 1 \
    > "$LOG/PW6CTMF_s96.log" 2>&1

  if [ -s "$OUT/PW6CTMF_s96.pt" ]; then
    rm -f "$OUT/PW6CTM_s96.pt"
  fi
elif [ "$MODE" = "r0_197" ]; then
  $PY -u /workspace/cx/agy_exp/train_wlob6.py \
    --name PW6CTR0_s197 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g60 --hzt 4,16,64,256 \
    --epochs 8.0 --bs 16 --chunk 1000 --lr 1e-3 --wd 0.015 --odrop 0.04 --ema 0.995 \
    --addvalid all --vrep 3 --subset data/subset_all.npy \
    --teacher ct/train_tchCT.npy --kd 30 --kdreg 1.0,0.75,0.75,2.0 --distreg 0.30,1.0,1.0,1.0 \
    --mirror "" --seed 197 --evals 1 --graph 1 \
    > "$LOG/PW6CTR0_s197.log" 2>&1

  $PY -u /workspace/cx/agy_exp/train_wlob6.py \
    --name PW6CTR0F_s197 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g60 --hzt 4,16,64,256 \
    --epochs 3.0 --bs 16 --chunk 1000 --lr 2e-4 --wd 0.01 --odrop 0.03 --ema 0.98 \
    --validonly all --vrep 1 \
    --teacher ct/train_tchCTF.npy --kd 30 --kdreg 1.0,0.75,0.75,2.0 --distreg 0.30,1.0,1.0,1.0 \
    --mirror "" --init "$OUT/PW6CTR0_s197.pt" \
    --seed 197 --evals 1 --graph 1 \
    > "$LOG/PW6CTR0F_s197.log" 2>&1

  if [ -s "$OUT/PW6CTR0F_s197.pt" ]; then
    rm -f "$OUT/PW6CTR0_s197.pt"
  fi
else
  echo "Unknown mode: $MODE"
  exit 2
fi
