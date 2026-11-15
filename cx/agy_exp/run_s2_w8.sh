#!/bin/bash
set -e
MODE=${1:-smoke_rg}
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

if [ "$MODE" = "smoke_rg" ]; then
  $PY -u /workspace/cx/agy_exp/train_wlob8.py \
    --name SMOKE_W8RG --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 --hzt 4,16,64,256 \
    --epochs 8.0 --bs 16 --chunk 1000 --lr 0.001 --wd 0.015 --odrop 0.04 --dist 1.0 \
    --addvalid v1 --vrep 3 \
    --teacher /dev/shm/train_tchTQU.npy --kd 30.0 --kdreg 1.0,0.75,0.75,2.0 \
    --mirror "" --seed 96 --evals 0 --graph 1 --max_batches 10
  rm -f "$OUT/SMOKE_W8RG.pt"
elif [ "$MODE" = "smoke_gd" ]; then
  $PY -u /workspace/cx/agy_exp/train_wlob8.py \
    --name SMOKE_W8GD --outdir "$OUT" \
    --cell gdelta-H6-k8-d32-c1536-g40 --hzt 4,16,64,256 \
    --epochs 8.0 --bs 16 --chunk 1000 --lr 0.001 --wd 0.015 --odrop 0.04 --dist 1.0 \
    --addvalid v1 --vrep 3 \
    --teacher /dev/shm/train_tchTQU.npy --kd 30.0 --kdreg 1.0,0.75,0.75,2.0 \
    --mirror "" --seed 96 --evals 0 --graph 1 --max_batches 10
  rm -f "$OUT/SMOKE_W8GD.pt"
elif [ "$MODE" = "t8" ]; then
  $PY -u /workspace/cx/agy_exp/train_wlob8.py \
    --name STW8T_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 --hzt 4,16,64,256 \
    --epochs 8.0 --bs 16 --chunk 1000 --lr 0.001 --wd 0.015 --odrop 0.04 --dist 1.0 \
    --addvalid v1 --vrep 3 \
    --teacher /dev/shm/train_tchTQU.npy --kd 30.0 --kdreg 1.0,0.75,0.75,2.0 \
    --mirror "" --seed 96 --evals 4 --graph 1 \
    > "$OUT/STW8T_s96.log" 2>&1
elif [ "$MODE" = "gd8" ]; then
  $PY -u /workspace/cx/agy_exp/train_wlob8.py \
    --name STW8GD_s96 --outdir "$OUT" \
    --cell gdelta-H6-k8-d32-c1536-g40 --hzt 4,16,64,256 \
    --epochs 8.0 --bs 16 --chunk 1000 --lr 0.001 --wd 0.015 --odrop 0.04 --dist 1.0 \
    --addvalid v1 --vrep 3 \
    --teacher /dev/shm/train_tchTQU.npy --kd 30.0 --kdreg 1.0,0.75,0.75,2.0 \
    --mirror "" --seed 96 --evals 4 --graph 1 \
    > "$OUT/STW8GD_s96.log" 2>&1
elif [ "$MODE" = "rg300" ]; then
  $PY -u /workspace/cx/agy_exp/train_wlob8.py \
    --name WLOB8ST_s300 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 --hzt 4,16,64,256 \
    --epochs 8.0 --bs 16 --chunk 1000 --lr 0.001 --wd 0.015 --odrop 0.04 --dist 1.0 \
    --addvalid "" --vrep 0 --kd 0.0 --mirror "" --seed 300 --evals 2 --graph 1 \
    > "$OUT/WLOB8ST_s300.log" 2>&1
fi
