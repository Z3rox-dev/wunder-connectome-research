#!/bin/bash
set -e
MODE=${1:-g96}
cd /workspace/cx
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NT=4
export CX_EVAL_BS=16
export CX_NOPIN=1
export CX_FASTSCAN=1
export CX_NO_THP=1
export CX_PREAD=1
export PYTHONPATH=/workspace/cx/agy_exp/pread_shim:/workspace/cx:${PYTHONPATH}
export GLIBC_TUNABLES="glibc.malloc.mmap_threshold=536870912:glibc.malloc.trim_threshold=2147483647:glibc.malloc.top_pad=536870912:glibc.malloc.arena_max=1"

PY=/workspace/cx_lit_dae_nov09_env/bin/python
OUT=/dev/shm/agy_w5

if [ "$MODE" = "g96" ]; then
  $PY -u /workspace/cx/agy_exp/train_wlob5.py \
    --name PW5GCT3M_s96 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g60 --hzt 4,16,64,256 \
    --epochs 8.0 --bs 16 --chunk 1000 --lr 1e-3 --wd 0.015 --odrop 0.04 --ema 0.995 \
    --addvalid all --vrep 3 --subset data/subset_all.npy \
    --teacher /dev/shm/agy_ct3/train_tchCT3.npy --kd 30 --kdreg 1.0,0.75,0.75,2.0 \
    --mirror exact --pmirror 0.5 --mirreg 1,2,3 --seed 96 --evals 1 --graph 1 \
    > "$OUT/PW5GCT3M_s96.log" 2>&1

  $PY -u /workspace/cx/agy_exp/train_wlob5.py \
    --name PW5GCT3MF_s96 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g60 --hzt 4,16,64,256 \
    --epochs 3.0 --bs 16 --chunk 1000 --lr 2e-4 --wd 0.01 --odrop 0.03 --ema 0.98 \
    --validonly all --vrep 1 \
    --teacher /dev/shm/agy_ct3/train_tchCT3F.npy --kd 30 --kdreg 1.0,0.75,0.75,2.0 \
    --mirror exact --pmirror 0.5 --mirreg 1,2,3 --init "$OUT/PW5GCT3M_s96.pt" \
    --seed 96 --evals 1 --graph 1 \
    > "$OUT/PW5GCT3MF_s96.log" 2>&1

  if [ -s "$OUT/PW5GCT3MF_s96.pt" ]; then
    rm -f "$OUT/PW5GCT3M_s96.pt"
  fi
else
  echo "Unknown mode: $MODE"
  exit 2
fi
