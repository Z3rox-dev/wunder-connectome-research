#!/bin/bash
set -euo pipefail
cd /workspace/cx
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NT=4
export CX_EVAL_BS=16
export CX_NOPIN=1
export CX_FASTSCAN=1
export CX_NO_THP=1
export CX_PREAD=1
export PYTHONPATH="/workspace/cx/agy_exp/pread_shim:/workspace/cx:${PYTHONPATH:-}"
export GLIBC_TUNABLES="glibc.malloc.mmap_threshold=536870912:glibc.malloc.trim_threshold=2147483647:glibc.malloc.top_pad=536870912:glibc.malloc.arena_max=1"

PY=/workspace/cx_lit_dae_nov09_env/bin/python
OUT=/dev/shm/agy_w5
mkdir -p "$OUT" /workspace/cx/agy_exp/logs

echo "=== [s2] START STW5GD_s96 $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
$PY -u /workspace/cx/agy_exp/train_wlob8.py \
  --name STW5GD_s96 --outdir "$OUT" --fe_ver 5 \
  --cell gdelta-H6-k8-d32-c1536-g40 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 \
  --epochs 8.0 --bs 16 --chunk 1000 --lr 0.001 --wd 0.015 --odrop 0.04 --ema 0.995 --dist 1.0 \
  --addvalid v1 --vrep 3 --teacher /dev/shm/train_tchTQU.npy --kd 30.0 \
  --kdreg 1.0,0.75,0.75,2.0 --mirror "" --seed 96 --evals 2 --save_all_evals 0 --graph 1 \
  > "$OUT/STW5GD_s96.log" 2>&1

echo "=== [s2] START eval_wl5gd_v2 $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
$PY -u /workspace/cx/agy_exp/eval_wlob8_gate.py --mode v2 --bs 8 \
  > "$OUT/eval_wl5gd_v2.log" 2>&1 || true

echo "=== [s2] START WLOB5GDST_s300 $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
$PY -u /workspace/cx/agy_exp/train_wlob8.py \
  --name WLOB5GDST_s300 --outdir "$OUT" --fe_ver 5 \
  --cell gdelta-H6-k8-d32-c1536-g40 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 \
  --epochs 8.0 --bs 16 --chunk 1000 --lr 0.001 --wd 0.015 --odrop 0.04 --ema 0.995 --dist 1.0 \
  --addvalid "" --vrep 0 --kd 0.0 --mirror "" --seed 300 --evals 2 --save_all_evals 0 --graph 1 \
  > "$OUT/WLOB5GDST_s300.log" 2>&1

echo "=== [s2] START eval_wl5gd_oop $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
$PY -u /workspace/cx/agy_exp/eval_wlob8_gate.py --mode oop --bs 8 \
  > "$OUT/eval_wl5gd_oop.log" 2>&1 || true

echo "=== [s2] ALL WL5GD DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
