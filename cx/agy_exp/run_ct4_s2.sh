#!/bin/bash
set -e
cd /workspace/cx
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NT=4
export CX_EVAL_BS=16
export CX_NOPIN=1
export CX_FASTSCAN=1
export CX_PREAD=1
export CX_NO_THP=1
export PYTHONPATH=/workspace/cx/agy_exp/pread_shim:/workspace/cx:${PYTHONPATH}
export GLIBC_TUNABLES="glibc.malloc.mmap_threshold=536870912:glibc.malloc.trim_threshold=2147483647:glibc.malloc.top_pad=536870912:glibc.malloc.arena_max=1"

PY=/workspace/cx_lit_dae_nov09_env/bin/python
OUT=/dev/shm/agy_ct4/runs
LOG=/dev/shm/agy_ct4/logs
T=/dev/shm/agy_ct4/train_tchCT4.npy
VT=/dev/shm/agy_ct4/valid_tchCT4.npy

mkdir -p "$OUT" "$LOG"
for f in "$T" "$VT" data/subset_all.npy; do
  [ -s "$f" ] || { echo "MISSING $f"; exit 1; }
done

run_job() {
  local nm=$1; shift
  if grep -q "^DONE" "$LOG/${nm}.log" 2>/dev/null && [ -s "$OUT/${nm}.pt" ]; then
    echo "[SKIP] ${nm} already DONE"
    return 0
  fi
  echo "[START] ${nm} $(date -u +%FT%TZ)"
  "$@" > "$LOG/${nm}.log" 2>&1
  if grep -q "^DONE" "$LOG/${nm}.log" 2>/dev/null && [ -s "$OUT/${nm}.pt" ]; then
    echo "[DONE] ${nm} $(date -u +%FT%TZ)"
    return 0
  fi
  echo "[FAIL] ${nm} $(date -u +%FT%TZ)"
  return 1
}

COMMON="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.04 --ema 0.995 --epochs 9.0 --wd 0.015 --addvalid all --vrep 1 --subset data/subset_all.npy --teacher $T --evals 2 --save_all_evals 0"

run_job PW5GCT4_s197 $PY -u agy_exp/train_wlob5.py --name PW5GCT4_s197 --outdir "$OUT" \
  --cell gla-H6-k8-d32-c1536-g60 $COMMON --mirror "" --seed 197

run_job PW5GCT4_s96 $PY -u agy_exp/train_wlob5.py --name PW5GCT4_s96 --outdir "$OUT" \
  --cell gla-H6-k8-d32-c1536-g40 $COMMON --mirror "" --seed 96

echo "=== CT4_S2_DONE $(date -u +%FT%TZ) ==="
