#!/bin/bash
# Wave-5 Honest V2 Student Gatekeepers + Production Unmirrored RGLRUv5 on s2 (3 GPU slots):
#   Slot 1: STW5T_s96 (unmirrored WL5-RGLRUv5-g80, TQU, kd=30) -> STW5M_s96 (mirrored WL5-RGLRUv5-g80, TQU, kd=30)
#   Slot 2: STW5GT_s96 (unmirrored WL5-GLAv5-g60, TQU, kd=30)  -> STW5GM_s96 (mirrored WL5-GLAv5-g60, TQU, kd=30)
#   Slot 3: STW5TK12_s96 (unmirrored WL5-RGLRUv5-g80, TQU, kd=12) -> PW5CT_s197 -> PW5CTF_s197 (unmirrored prod WL5-RGLRUv5-g60)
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
ST=/workspace/cx/logs/night_s2.status
T=/dev/shm/cl_r/train_tchCT.npy
TF=/dev/shm/cl_r/train_tchCTF.npy
TTQU=/dev/shm/train_tchTQU.npy

mkdir -p "$OUT"
rm -f "$OUT/WAVE5_S2_DONE" "$OUT/WAVE5_S2_FAIL"
ln -sfn "$T" "$TF"

for f in "$T" /dev/shm/cl_r/valid_tchCT.npy /dev/shm/cl_r/valid_tchCTF.npy "$TTQU" /dev/shm/valid_tchTQU.npy; do
  [ -s "$f" ] || { echo "MISSING $f"; exit 1; }
done

echo "WAVE5_S2_START $(date -u +%FT%TZ)" >> "$ST"
echo "=== WAVE 5 S2 START $(date -u +%FT%TZ) ==="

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
    echo "${nm} try ${try} failed $(date -u +%FT%TZ)" >> "$ST"
    sleep 5
  done
  return 1
}

W5_BASE="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"

# Slot 1: WorldLOB5-RGLRUv5 Honest V2 Gatekeepers (unmirrored STW5T_s96 -> mirrored STW5M_s96)
(
  run_w5 STW5T_s96 $PY -u agy_exp/train_wlob5.py --name STW5T_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 $W5_BASE --kd 30 --mirror "" \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid v1 --vrep 3 --teacher "$TTQU" --seed 96 --evals 2 && \
  run_w5 STW5M_s96 $PY -u agy_exp/train_wlob5.py --name STW5M_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 $W5_BASE --kd 30 --mirror exact --pmirror 0.5 --mirreg 1,2,3 \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid v1 --vrep 3 --teacher "$TTQU" --seed 96 --evals 2
) &
P1=$!
sleep 15

# Slot 2: Orthogonal WorldLOB5-GLAv5 Honest V2 Gatekeepers (unmirrored STW5GT_s96 -> mirrored STW5GM_s96)
(
  run_w5 STW5GT_s96 $PY -u agy_exp/train_wlob5.py --name STW5GT_s96 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g60 $W5_BASE --kd 30 --mirror "" \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid v1 --vrep 3 --teacher "$TTQU" --seed 96 --evals 2 && \
  run_w5 STW5GM_s96 $PY -u agy_exp/train_wlob5.py --name STW5GM_s96 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g60 $W5_BASE --kd 30 --mirror exact --pmirror 0.5 --mirreg 1,2,3 \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid v1 --vrep 3 --teacher "$TTQU" --seed 96 --evals 2
) &
P2=$!
sleep 15

# Slot 3: Calibrated-KD Gatekeeper STW5TK12_s96 (kd=12) -> Unmirrored Production PW5CT_s197 -> PW5CTF_s197
(
  run_w5 STW5TK12_s96 $PY -u agy_exp/train_wlob5.py --name STW5TK12_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 $W5_BASE --kd 12 --mirror "" \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid v1 --vrep 3 --teacher "$TTQU" --seed 96 --evals 2 && \
  run_w5 PW5CT_s197 $PY -u agy_exp/train_wlob5.py --name PW5CT_s197 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g60 $W5_BASE --kd 30 --mirror "" \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid all --vrep 3 --subset data/subset_all.npy --teacher "$T" --seed 197 --evals 1 && \
  run_w5 PW5CTF_s197 $PY -u agy_exp/train_wlob5.py --name PW5CTF_s197 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g60 $W5_BASE --kd 30 --mirror "" \
    --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 \
    --addvalid v1 --vrep 1 --validonly all --teacher "$TF" --init "$OUT/PW5CT_s197.pt" --seed 197 --evals 1 && \
  rm -f "$OUT/PW5CT_s197.pt"
) &
P3=$!

FAIL=0
wait $P1 || FAIL=1
wait $P2 || FAIL=1
wait $P3 || FAIL=1

if [ "$FAIL" -eq 0 ]; then
  touch "$OUT/WAVE5_S2_DONE"
  echo "WAVE5_S2_DONE $(date -u +%FT%TZ)" >> "$ST"
  echo "=== ALL WAVE 5 S2 JOBS SUCCEEDED $(date -u +%FT%TZ) ==="
else
  touch "$OUT/WAVE5_S2_FAIL"
  echo "WAVE5_S2_FAIL $(date -u +%FT%TZ)" >> "$ST"
  echo "=== WAVE 5 S2 FAILED $(date -u +%FT%TZ) ==="
  exit 1
fi
