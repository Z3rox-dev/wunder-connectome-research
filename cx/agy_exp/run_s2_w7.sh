#!/bin/bash
set -e
MODE=${1:-smoke}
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

if [ "$MODE" = "smoke" ]; then
  $PY -u /workspace/cx/agy_exp/train_wlob7.py \
    --name SMOKE_W7 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 --hzt 4,16,64,256 \
    --epochs 8.0 --addvalid v1 --vrep 3 \
    --teacher /dev/shm/train_tchTQU.npy --kd 30 --kdreg 0.5,0.5,0.5,2.0 \
    --mirror "" --seed 96 --evals 0 --graph 1 --max_batches 20
  rm -f "$OUT/SMOKE_W7.pt"
elif [ "$MODE" = "smoke_gd" ]; then
  $PY -u /workspace/cx/agy_exp/train_wlob7.py \
    --name SMOKE_GD7 --outdir "$OUT" \
    --cell gdelta-H6-k8-d32-c1536-g40 --hzt 4,16,64,256 \
    --epochs 8.0 --addvalid v1 --vrep 3 \
    --teacher /dev/shm/train_tchTQU.npy --kd 30 --kdreg 0.5,0.5,0.5,2.0 \
    --mirror "" --seed 96 --evals 0 --graph 1 --max_batches 20
  rm -f "$OUT/SMOKE_GD7.pt"
elif [ "$MODE" = "t7" ]; then
  $PY -u /workspace/cx/agy_exp/train_wlob7.py \
    --name STW7T_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 --hzt 4,16,64,256 \
    --epochs 8.0 --addvalid v1 --vrep 3 \
    --teacher /dev/shm/train_tchTQU.npy --kd 30 --kdreg 0.5,0.5,0.5,2.0 \
    --mirror "" --seed 96 --evals 2 --graph 1 \
    > "$OUT/STW7T_s96.log" 2>&1
elif [ "$MODE" = "r0" ]; then
  $PY -u /workspace/cx/agy_exp/train_wlob7.py \
    --name STW7R0_s96 --outdir "$OUT" \
    --cell mingru-H192-k4-c1536 --ring_m 0 --hz 0 --dist 0.5 \
    --epochs 10.0 --addvalid v1 --vrep 3 \
    --teacher /dev/shm/train_tchTQU.npy --kd 30 --kdreg 2.5,0.75,0.75,1.0 \
    --mirror "" --seed 96 --evals 2 --graph 1 \
    > "$OUT/STW7R0_s96.log" 2>&1
elif [ "$MODE" = "gd" ]; then
  $PY -u /workspace/cx/agy_exp/train_wlob7.py \
    --name STW7GD_s96 --outdir "$OUT" \
    --cell gdelta-H6-k8-d32-c1536-g40 --hzt 4,16,64,256 \
    --epochs 8.0 --addvalid v1 --vrep 3 \
    --teacher /dev/shm/train_tchTQU.npy --kd 30 --kdreg 0.5,0.5,0.5,2.0 \
    --mirror "" --seed 96 --evals 2 --graph 1 \
    > "$OUT/STW7GD_s96.log" 2>&1
fi
