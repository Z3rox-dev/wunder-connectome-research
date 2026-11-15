#!/bin/bash
# Wave-5.5 / CT3 on s2 (uses ONLY the 2 freed GPU slots alongside STW5GM_s96 -> max 3 jobs total):
#   Lane A (Breakthrough Probe -> Gate 2 V2 Honest Student):
#     STW5H0_s96 (WorldLOB5 RGLRUv5-g80 with hz=0, dist=0.4, kdreg=0.5,0.75,0.75,2.0 at fixed TQU)
#     -> WL5GP_s300 (GLAv5 g80 production label member for CT3)
#   Lane B (CT3 Orthogonal GLAv5 Production Label Members):
#     WL5GP_s96 (g40) -> WL5GP_s197 (g60)
set -e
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
TTQU=/dev/shm/train_tchTQU.npy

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
    sleep 5
  done
  return 1
}

W5_MEM="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --epochs 7.0 --kd 0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 1 --save_all_evals 0"

# Lane A: STW5H0_s96 (hz=0, dist=0.4 breakthrough student test) -> WL5GP_s300 (g80)
(
  run_w5 STW5H0_s96 $PY -u agy_exp/train_wlob5.py --name STW5H0_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 \
    --hzt "" --hz 0 --dist 0.4 --kd 30 --kdreg 0.5,0.75,0.75,2.0 --mirror "" \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid v1 --vrep 3 --teacher "$TTQU" --seed 96 --evals 2 --save_all_evals 0 && \
  run_w5 WL5GP_s300 $PY -u agy_exp/train_wlob5.py --name WL5GP_s300 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g80 $W5_MEM --seed 300
) &
PA=$!
sleep 20

# Lane B: WL5GP_s96 (g40) -> WL5GP_s197 (g60)
(
  run_w5 WL5GP_s96 $PY -u agy_exp/train_wlob5.py --name WL5GP_s96 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g40 $W5_MEM --seed 96 && \
  run_w5 WL5GP_s197 $PY -u agy_exp/train_wlob5.py --name WL5GP_s197 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g60 $W5_MEM --seed 197
) &
PB=$!

wait $PA $PB
touch "$OUT/W5GP_S2_DONE"
echo "=== W5GP_S2_DONE $(date -u +%FT%TZ) ==="
