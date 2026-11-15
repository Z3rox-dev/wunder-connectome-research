#!/bin/bash
set -e
cd /workspace/cx
export CUDA_VISIBLE_DEVICES=0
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
mkdir -p "$OUT"

$PY -u /workspace/cx/agy_exp/train_wlob8.py \
  --name WLOB8GDST_s300 --outdir "$OUT" \
  --cell gdelta-H6-k8-d32-c1536-g40 --hzt 4,16,64,256 \
  --epochs 8.0 --bs 16 --chunk 1000 --lr 0.001 --wd 0.015 --odrop 0.04 --dist 1.0 \
  --addvalid "" --vrep 0 --kd 0.0 --mirror "" --seed 300 --evals 2 --graph 1 \
  > "$OUT/WLOB8GDST_s300.log" 2>&1

$PY -u /workspace/cx/agy_exp/train_wlob8.py \
  --name WLOB8ST_s300 --outdir "$OUT" \
  --cell rglru-H192-k4-c1536-g80 --hzt 4,16,64,256 \
  --epochs 8.0 --bs 16 --chunk 1000 --lr 0.001 --wd 0.015 --odrop 0.04 --dist 1.0 \
  --addvalid "" --vrep 0 --kd 0.0 --mirror "" --seed 300 --evals 2 --graph 1 \
  > "$OUT/WLOB8ST_s300.log" 2>&1

$PY -u /workspace/cx/agy_exp/eval_wlob8_gate.py --mode oop --bs 8 \
  > "$OUT/eval_wlob8_oop.log" 2>&1
