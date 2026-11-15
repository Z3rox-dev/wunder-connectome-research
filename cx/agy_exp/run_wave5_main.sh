#!/bin/bash
# Wave-5 Out-of-Period Solo-Train Gatekeepers + Production Twins on main (3 GPU slots, <42MB disk):
#   Slot 1: WLOB5ST_s300 (solo-train OOP 1873-seq valid check) -> PW5CTM_s96 -> PW5CTMF_s96 (mirrored WL5-RGLRUv5-g80)
#   Slot 2: WLOB5GST_s300 (solo-train OOP GLA check)           -> PW5GCTM_s197 -> PW5GCTMF_s197 (mirrored WL5-GLAv5-g60)
#   Slot 3: PW5GCT_s300 -> PW5GCTF_s300 (unmirrored WL5-GLAv5-g60) -> PW5CT_s96 -> PW5CTF_s96 (unmirrored WL5-RGLRUv5-g60)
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
rm -f "$LOG/WAVE5_MAIN_DONE" "$LOG/WAVE5_MAIN_FAIL"

for f in "$T" "$TF" ct/valid_tchCT.npy ct/valid_tchCTF.npy; do
  [ -s "$f" ] || { echo "MISSING $f"; exit 1; }
done

echo "WAVE5_MAIN_START $(date -u +%FT%TZ)" >> "$ST"
echo "=== WAVE 5 MAIN START $(date -u +%FT%TZ) ==="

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

W5_PROD="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
W5_MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"

# Slot 1: Solo-Train OOP Gatekeeper WLOB5ST_s300 (~32m) -> Mirrored Production PW5CTM_s96 -> PW5CTMF_s96
(
  run_job WLOB5ST_s300 $PY -u agy_exp/train_wlob5.py --name WLOB5ST_s300 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g40 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 \
    --epochs 7.0 --addvalid "" --vrep 0 --kd 0 $W5_MIR --evals 2 --save_all_evals 0 --seed 300 && \
  run_job PW5CTM_s96 $PY -u agy_exp/train_wlob5.py --name PW5CTM_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 $W5_PROD $W5_MIR \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid all --vrep 3 --subset data/subset_all.npy --teacher "$T" --seed 96 --evals 1 && \
  run_job PW5CTMF_s96 $PY -u agy_exp/train_wlob5.py --name PW5CTMF_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 $W5_PROD $W5_MIR \
    --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 \
    --addvalid v1 --vrep 1 --validonly all --teacher "$TF" --init "$OUT/PW5CTM_s96.pt" --seed 96 --evals 1 && \
  rm -f "$OUT/PW5CTM_s96.pt"
) &
P1=$!
sleep 25

# Slot 2: Solo-Train OOP GLA Gatekeeper WLOB5GST_s300 (~34m) -> Mirrored Production PW5GCTM_s197 -> PW5GCTMF_s197
(
  run_job WLOB5GST_s300 $PY -u agy_exp/train_wlob5.py --name WLOB5GST_s300 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g40 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 \
    --epochs 7.0 --addvalid "" --vrep 0 --kd 0 $W5_MIR --evals 2 --save_all_evals 0 --seed 300 && \
  run_job PW5GCTM_s197 $PY -u agy_exp/train_wlob5.py --name PW5GCTM_s197 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g60 $W5_PROD $W5_MIR \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid all --vrep 3 --subset data/subset_all.npy --teacher "$T" --seed 197 --evals 1 && \
  run_job PW5GCTMF_s197 $PY -u agy_exp/train_wlob5.py --name PW5GCTMF_s197 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g60 $W5_PROD $W5_MIR \
    --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 \
    --addvalid v1 --vrep 1 --validonly all --teacher "$TF" --init "$OUT/PW5GCTM_s197.pt" --seed 197 --evals 1 && \
  rm -f "$OUT/PW5GCTM_s197.pt"
) &
P2=$!
sleep 25

# Slot 3: Unmirrored Production PW5GCT_s300 -> PW5GCTF_s300 (GLA for r3/r0) -> PW5CT_s96 -> PW5CTF_s96 (RGLRU)
(
  run_job PW5GCT_s300 $PY -u agy_exp/train_wlob5.py --name PW5GCT_s300 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g60 $W5_PROD --mirror "" \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid all --vrep 3 --subset data/subset_all.npy --teacher "$T" --seed 300 --evals 1 && \
  run_job PW5GCTF_s300 $PY -u agy_exp/train_wlob5.py --name PW5GCTF_s300 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g60 $W5_PROD --mirror "" \
    --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 \
    --addvalid v1 --vrep 1 --validonly all --teacher "$TF" --init "$OUT/PW5GCT_s300.pt" --seed 300 --evals 1 && \
  rm -f "$OUT/PW5GCT_s300.pt" && \
  run_job PW5CT_s96 $PY -u agy_exp/train_wlob5.py --name PW5CT_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g60 $W5_PROD --mirror "" \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid all --vrep 3 --subset data/subset_all.npy --teacher "$T" --seed 96 --evals 1 && \
  run_job PW5CTF_s96 $PY -u agy_exp/train_wlob5.py --name PW5CTF_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g60 $W5_PROD --mirror "" \
    --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 \
    --addvalid v1 --vrep 1 --validonly all --teacher "$TF" --init "$OUT/PW5CT_s96.pt" --seed 96 --evals 1 && \
  rm -f "$OUT/PW5CT_s96.pt"
) &
P3=$!

FAIL=0
wait $P1 || FAIL=1
wait $P2 || FAIL=1
wait $P3 || FAIL=1

if [ "$FAIL" -eq 0 ]; then
  touch "$LOG/WAVE5_MAIN_DONE"
  echo "WAVE5_MAIN_DONE $(date -u +%FT%TZ)" >> "$ST"
  echo "=== ALL WAVE 5 MAIN JOBS SUCCEEDED $(date -u +%FT%TZ) ==="
  ls -lh "$OUT"/PW5*.pt "$OUT"/WLOB5*.pt
else
  touch "$LOG/WAVE5_MAIN_FAIL"
  echo "WAVE5_MAIN_FAIL $(date -u +%FT%TZ)" >> "$ST"
  echo "=== WAVE 5 MAIN HAD FAILURES $(date -u +%FT%TZ) ==="
  exit 1
fi
