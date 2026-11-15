#!/bin/bash
# Wave-4 Production Distillation on main (3 GPU slots, ~100m wall-clock, <36MB disk):
#   Slot 1: PW4CTM_s96  -> PW4CTMF_s96  (WorldLOB4-RGLRUv4 g80, exact mirror r1..3, CT -> CTF)
#   Slot 2: PW4CTM_s300 -> PW4CTMF_s300 (WorldLOB4-RGLRUv4 g80, exact mirror r1..3, CT -> CTF)
#   Slot 3: PW4MCTM_s197 -> PW4MCTMF_s197 -> PW4MCTM_s96 -> PW4MCTMF_s96 (WorldLOB4-MinGRU, exact mirror r1..3, CT -> CTF)
set -e
cd /workspace/cx
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NT=4
export CX_EVAL_BS=16
export CX_NOPIN=1
export CX_FASTSCAN=1

PY=/venv/main/bin/python
OUT=/workspace/cx/agy_exp/runs
LOG=/workspace/cx/agy_exp/logs
ST=/workspace/cx/logs/night_main.status
T=ct/train_tchCT.npy
TF=ct/train_tchCTF.npy

mkdir -p "$OUT" "$LOG"
rm -f "$LOG/WAVE4_MAIN_DONE" "$LOG/WAVE4_MAIN_FAIL"

for f in "$T" "$TF" ct/valid_tchCT.npy ct/valid_tchCTF.npy; do
  [ -s "$f" ] || { echo "MISSING $f"; exit 1; }
done

echo "WAVE4_MAIN_START $(date -u +%FT%TZ)" >> "$ST"
echo "=== WAVE 4 MAIN START $(date -u +%FT%TZ) ==="

run_job() {
  local nm=$1; shift
  for try in 1 2; do
    if grep -q "^DONE" "$LOG/${nm}.log" 2>/dev/null && [ -s "$OUT/${nm}.pt" ]; then
      echo "[SKIP] ${nm} already DONE"
      return 0
    fi
    echo "[START] ${nm} try=${try} $(date -u +%FT%TZ)"
    "$@" > "$LOG/${nm}.log" 2>&1 || true
    if grep -q "^DONE" "$LOG/${nm}.log" 2>/dev/null && [ -s "$OUT/${nm}.pt" ]; then
      echo "[DONE] ${nm} $(date -u +%FT%TZ)"
      return 0
    fi
    echo "${nm} try ${try} failed $(date -u +%FT%TZ)" >> "$ST"
    sleep 5
  done
  return 1
}

W4_COMMON="--layers 3 --hid 192 --s_hid 48 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 0.25 --hzm 0.5 --tdb 1.0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"

# Slot 1: RGLRUv4-g80 seed 96 + F-step
(
  run_job PW4CTM_s96 $PY -u agy_exp/train_wlob4.py --name PW4CTM_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 $W4_COMMON \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid all --vrep 3 --subset data/subset_all.npy --teacher "$T" --seed 96 --evals 1 && \
  run_job PW4CTMF_s96 $PY -u agy_exp/train_wlob4.py --name PW4CTMF_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 $W4_COMMON \
    --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 \
    --addvalid v1 --vrep 1 --validonly all --teacher "$TF" --init "$OUT/PW4CTM_s96.pt" --seed 96 --evals 1
) &
P1=$!
sleep 40

# Slot 2: RGLRUv4-g80 seed 300 + F-step
(
  run_job PW4CTM_s300 $PY -u agy_exp/train_wlob4.py --name PW4CTM_s300 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 $W4_COMMON \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid all --vrep 3 --subset data/subset_all.npy --teacher "$T" --seed 300 --evals 1 && \
  run_job PW4CTMF_s300 $PY -u agy_exp/train_wlob4.py --name PW4CTMF_s300 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 $W4_COMMON \
    --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 \
    --addvalid v1 --vrep 1 --validonly all --teacher "$TF" --init "$OUT/PW4CTM_s300.pt" --seed 300 --evals 1
) &
P2=$!
sleep 40

# Slot 3: WorldLOB4-MinGRU seed 197 + F-step, followed sequentially by seed 96 + F-step (~50m each)
(
  run_job PW4MCTM_s197 $PY -u agy_exp/train_wlob4.py --name PW4MCTM_s197 --outdir "$OUT" \
    --cell mingru-H192-k4-c1536 $W4_COMMON \
    --odrop 0.04 --ema 0.995 --epochs 8.5 --wd 0.015 \
    --addvalid all --vrep 3 --subset data/subset_all.npy --teacher "$T" --seed 197 --evals 1 && \
  run_job PW4MCTMF_s197 $PY -u agy_exp/train_wlob4.py --name PW4MCTMF_s197 --outdir "$OUT" \
    --cell mingru-H192-k4-c1536 $W4_COMMON \
    --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 \
    --addvalid v1 --vrep 1 --validonly all --teacher "$TF" --init "$OUT/PW4MCTM_s197.pt" --seed 197 --evals 1 && \
  run_job PW4MCTM_s96 $PY -u agy_exp/train_wlob4.py --name PW4MCTM_s96 --outdir "$OUT" \
    --cell mingru-H192-k4-c1536 $W4_COMMON \
    --odrop 0.04 --ema 0.995 --epochs 8.5 --wd 0.015 \
    --addvalid all --vrep 3 --subset data/subset_all.npy --teacher "$T" --seed 96 --evals 1 && \
  run_job PW4MCTMF_s96 $PY -u agy_exp/train_wlob4.py --name PW4MCTMF_s96 --outdir "$OUT" \
    --cell mingru-H192-k4-c1536 $W4_COMMON \
    --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 \
    --addvalid v1 --vrep 1 --validonly all --teacher "$TF" --init "$OUT/PW4MCTM_s96.pt" --seed 96 --evals 1
) &
P3=$!

FAIL=0
wait $P1 || FAIL=1
wait $P2 || FAIL=1
wait $P3 || FAIL=1

for nm in PW4CTMF_s96 PW4CTMF_s300 PW4MCTMF_s197 PW4MCTMF_s96; do
  [ -s "$OUT/${nm}.pt" ] || FAIL=1
done

if [ "$FAIL" -eq 0 ]; then
  touch "$LOG/WAVE4_MAIN_DONE"
  echo "WAVE4_MAIN_DONE $(date -u +%FT%TZ)" >> "$ST"
  echo "=== ALL WAVE 4 MAIN JOBS SUCCEEDED $(date -u +%FT%TZ) ==="
  ls -lh "$OUT"/PW4*.pt
else
  touch "$LOG/WAVE4_MAIN_FAIL"
  echo "WAVE4_MAIN_FAIL $(date -u +%FT%TZ)" >> "$ST"
  echo "=== WAVE 4 MAIN HAD FAILURES $(date -u +%FT%TZ) ==="
  exit 1
fi
