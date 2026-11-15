#!/bin/bash
set -e
MODE=${1:-ctrl}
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

if [ "$MODE" = "ctrl" ]; then
  $PY -u /workspace/cx/agy_exp/train_wlob6.py \
    --name STW6T_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 --hzt 4,16,64,256 \
    --epochs 8.0 --addvalid v1 --vrep 3 \
    --teacher /dev/shm/train_tchTQU.npy --kd 30 --kdreg 0.5,0.5,0.5,2.0 \
    --mirror "" --seed 96 --evals 2 --graph 1 \
    > "$OUT/STW6T_s96.log" 2>&1
elif [ "$MODE" = "r0" ]; then
  $PY -u /workspace/cx/agy_exp/train_wlob6.py \
    --name STW6TR0_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 --hzt 4,16,64,256 \
    --epochs 8.0 --addvalid v1 --vrep 3 \
    --teacher /dev/shm/train_tchTQU.npy --kd 30 --kdreg 1.0,0.5,0.5,2.0 --distreg 0.30,1.0,1.0,1.0 \
    --mirror "" --seed 96 --evals 2 --graph 1 \
    > "$OUT/STW6TR0_s96.log" 2>&1
else
  echo "Unknown mode: $MODE"
  exit 2
fi
