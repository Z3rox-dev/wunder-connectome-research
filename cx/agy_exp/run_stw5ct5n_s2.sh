#!/bin/bash
set -e
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1 CX_PREAD=1 CX_NO_THP=1
export PYTHONPATH=/workspace/cx/agy_exp/pread_shim:/workspace/cx:${PYTHONPATH}
export GLIBC_TUNABLES="glibc.malloc.mmap_threshold=536870912:glibc.malloc.trim_threshold=2147483647:glibc.malloc.top_pad=536870912:glibc.malloc.arena_max=1"

PY=/workspace/cx_lit_dae_nov09_env/bin/python
OUT=/dev/shm/agy_ct5/runs
LOG=/dev/shm/agy_ct5/logs
T=/dev/shm/agy_ct5/train_tchCT5.npy
VT=/dev/shm/agy_ct5/valid_tchCT5.npy

mkdir -p "$OUT" "$LOG"
[ -s "$T" ] && [ -s "$VT" ] || { echo "MISSING CT5 teachers"; exit 1; }

echo "[START] STW5CT5N_s96 $(date -u +%FT%TZ)"
$PY -u agy_exp/train_wlob5.py --name STW5CT5N_s96 --outdir "$OUT" \
  --cell rglru-H192-k4-c1536-g80 --layers 3 --hid 192 --epochs 8.0 \
  --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 \
  --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 \
  --kd 30 --kdreg 1.0,0.75,0.75,2.0 \
  --save_all_evals 0 --mirror "" \
  --odrop 0.04 --ema 0.995 --wd 0.015 \
  --addvalid "" --vrep 0 --subset "" \
  --teacher "$T" --seed 96 --evals 2 --graph 1 > "$LOG/STW5CT5N_s96.log" 2>&1

grep -q "^DONE" "$LOG/STW5CT5N_s96.log" && [ -s "$OUT/STW5CT5N_s96.pt" ] || { echo "[FAIL] STW5CT5N_s96"; exit 1; }
echo "=== STW5CT5N_S2_DONE $(date -u +%FT%TZ) ==="
