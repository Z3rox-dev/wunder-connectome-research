#!/bin/bash
# CT3 Orthogonal GLAv5 Label Members on s2 (Slot 3 freed by STW5GM_s96):
#   Usage: ./run_s2_ct3_v2.sh <mode>
#     mode=s300  -> runs WL5GV1_s300 (g80) -> WL5GV2_s300 (g80) in Slot 3
#     mode=v2_96 -> runs WL5GV2_s96 (g40) in Lane A2 after W5GP_S2_DONE
#     mode=v2_197-> runs WL5GV2_s197 (g60) in Lane B2 after W5GP_S2_DONE
set -e
MODE=${1:-s300}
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

run_w5() {
  local nm=$1; shift
  for try in 1 2; do
    if grep -q "^DONE" "$OUT/${nm}.log" 2>/dev/null && [ -s "$OUT/${nm}.pt" ]; then
      echo "[SKIP] ${nm} already DONE"
      return 0
    fi
    echo "[START] ${nm} try=${try} $(date -u +%FT%TZ)"
    "$@" > "$OUT/${nm}.log" 2>&1 || true
    if grep -q "^DONE" "$OUT/${nm}.log" 2>/dev/null && [ -s "$OUT/${nm}.pt" ]; then
      echo "[DONE] ${nm} $(date -u +%FT%TZ)"
      return 0
    fi
  done
  return 1
}

COMMON="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --epochs 7.0 --kd 0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --vrep 3 --subset data/subset_all.npy --evals 1 --save_all_evals 0"

if [ "$MODE" = "s300" ]; then
  run_w5 WL5GV1_s300 $PY -u agy_exp/train_wlob5.py --name WL5GV1_s300 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g80 $COMMON --addvalid v1 --seed 300
  run_w5 WL5GV2_s300 $PY -u agy_exp/train_wlob5.py --name WL5GV2_s300 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g80 $COMMON --addvalid v2 --seed 300
elif [ "$MODE" = "v2_96" ]; then
  run_w5 WL5GV2_s96 $PY -u agy_exp/train_wlob5.py --name WL5GV2_s96 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g40 $COMMON --addvalid v2 --seed 96
elif [ "$MODE" = "v2_197" ]; then
  run_w5 WL5GV2_s197 $PY -u agy_exp/train_wlob5.py --name WL5GV2_s197 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g60 $COMMON --addvalid v2 --seed 197
fi
