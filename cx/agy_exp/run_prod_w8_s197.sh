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

PY=/venv/main/bin/python
OUT=/dev/shm/agy_runs
LOG=/workspace/cx/agy_exp/logs
mkdir -p "$OUT" "$LOG"

$PY -u /workspace/cx/agy_exp/train_wlob8.py \
  --name PW8GDCT_s197 --outdir "$OUT" \
  --cell gdelta-H6-k8-d32-c1536-g40 --hzt 4,16,64,256 \
  --epochs 8.0 --bs 16 --chunk 1000 --lr 0.001 --wd 0.015 --odrop 0.04 --dist 1.0 \
  --subset data/subset_all.npy --addvalid all --vrep 3 \
  --teacher ct/train_tchCT.npy --kd 30.0 --kdreg 1.0,0.75,0.75,2.0 \
  --mirror "" --seed 197 --evals 1 --graph 1 \
  > "$LOG/PW8GDCT_s197.log" 2>&1

$PY -u /workspace/cx/agy_exp/train_wlob8.py \
  --name PW8GDCTF_s197 --outdir "$OUT" \
  --cell gdelta-H6-k8-d32-c1536-g40 --hzt 4,16,64,256 \
  --validonly all --addvalid v1 --vrep 1 \
  --teacher ct/train_tchCTF.npy --kd 30.0 --kdreg 1.0,0.75,0.75,2.0 \
  --epochs 3.0 --bs 16 --chunk 1000 --lr 0.0002 --wd 0.01 --odrop 0.03 --ema 0.98 \
  --init "$OUT/PW8GDCT_s197.pt" --mirror "" --seed 197 --evals 1 --graph 1 \
  > "$LOG/PW8GDCTF_s197.log" 2>&1

rm -f "$OUT/PW8GDCT_s197.pt"

$PY -u /workspace/cx/agy_exp/train_wlob8.py \
  --name PW8CT_s197 --outdir "$OUT" \
  --cell rglru-H192-k4-c1536-g80 --hzt 4,16,64,256 \
  --epochs 8.0 --bs 16 --chunk 1000 --lr 0.001 --wd 0.015 --odrop 0.04 --dist 1.0 \
  --subset data/subset_all.npy --addvalid all --vrep 3 \
  --teacher ct/train_tchCT.npy --kd 30.0 --kdreg 1.0,0.75,0.75,2.0 \
  --mirror "" --seed 197 --evals 1 --graph 1 \
  > "$LOG/PW8CT_s197.log" 2>&1

$PY -u /workspace/cx/agy_exp/train_wlob8.py \
  --name PW8CTF_s197 --outdir "$OUT" \
  --cell rglru-H192-k4-c1536-g80 --hzt 4,16,64,256 \
  --validonly all --addvalid v1 --vrep 1 \
  --teacher ct/train_tchCTF.npy --kd 30.0 --kdreg 1.0,0.75,0.75,2.0 \
  --epochs 3.0 --bs 16 --chunk 1000 --lr 0.0002 --wd 0.01 --odrop 0.03 --ema 0.98 \
  --init "$OUT/PW8CT_s197.pt" --mirror "" --seed 197 --evals 1 --graph 1 \
  > "$LOG/PW8CTF_s197.log" 2>&1

rm -f "$OUT/PW8CT_s197.pt"
