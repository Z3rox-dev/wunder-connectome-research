#!/bin/bash
# Wave-4 Production + Honest Out-of-Period V2 Benchmark on s2 (3 GPU slots, ~105m wall-clock):
#   Slot 1: STW4M_s96 (RGLRUv4 g80, train+V1x3, TQU) -> STW4MM_s96 (MinGRU-v4, train+V1x3, TQU) [100% unseen V2!]
#   Slot 2: PW4CTM_s197 -> PW4CTMF_s197 (WorldLOB4-RGLRUv4 g60, exact mirror r1..3, CT -> CTF)
#   Slot 3: MA15CTK_s300 -> MA15CTKF_s300 -> MA25CTK_s96 -> MA25CTKF_s96 (r0 MinGRU without sx, boosted kdreg=1.5 on r0 for quiet cells, CT -> CTF)
set -e
cd /workspace/cx
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NT=4
export CX_EVAL_BS=16
export CX_NOPIN=1
export CX_FASTSCAN=1
export CX_PREAD=1
export PYTHONPATH=/workspace/cx/agy_exp/pread_shim:${PYTHONPATH}
export MALLOC_ARENA_MAX=1
export MALLOC_MMAP_THRESHOLD_=2147483647
export MALLOC_TRIM_THRESHOLD_=-1
export MALLOC_TOP_PAD_=2147483647

PY=/workspace/cx_lit_dae_nov09_env/bin/python
OUT=/dev/shm/agy_w4
ST=/workspace/cx/logs/night_s2.status
T=/dev/shm/cl_r/train_tchCT.npy
TF=/dev/shm/cl_r/train_tchCTF.npy
TTQU=/dev/shm/train_tchTQU.npy

mkdir -p "$OUT"
rm -f "$OUT/WAVE4_S2_DONE" "$OUT/WAVE4_S2_FAIL"
ln -sfn "$T" "$TF"

for f in "$T" /dev/shm/cl_r/valid_tchCT.npy /dev/shm/cl_r/valid_tchCTF.npy "$TTQU" /dev/shm/valid_tchTQU.npy; do
  [ -s "$f" ] || { echo "MISSING $f"; exit 1; }
done

echo "WAVE4_S2_START $(date -u +%FT%TZ)" >> "$ST"
echo "=== WAVE 4 S2 START $(date -u +%FT%TZ) ==="

run_w4() {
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

run_mg() {
  local nm=$1; local check_pt=$2; shift 2
  for try in 1 2; do
    if grep -q "^DONE" "$OUT/${nm}.log" 2>/dev/null && [ -s "$check_pt" ]; then
      echo "[SKIP] ${nm} already DONE"
      return 0
    fi
    echo "[START] ${nm} try=${try} $(date -u +%FT%TZ)"
    CX_QTD=1 "$@" > "$OUT/${nm}.log" 2>&1 || true
    if grep -q "^DONE" "$OUT/${nm}.log" 2>/dev/null && [ -s "$check_pt" ]; then
      echo "[DONE] ${nm} $(date -u +%FT%TZ)"
      return 0
    fi
    echo "${nm} try ${try} failed $(date -u +%FT%TZ)" >> "$ST"
    sleep 5
  done
  return 1
}

W4_COMMON="--layers 3 --hid 192 --s_hid 48 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 0.25 --hzm 0.5 --tdb 1.0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
MG_K="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 1.5,1.0,1.0,2.0 --compile 1 --fast 1 --graph 1"

# Slot 1: 100% Honest Out-of-Period V2 Student Benchmarks (train + V1x3, TQU teacher, seed 96)
(
  run_w4 STW4M_s96 $PY -u agy_exp/train_wlob4.py --name STW4M_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 $W4_COMMON \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid v1 --vrep 3 --teacher "$TTQU" --seed 96 --evals 2 && \
  run_w4 STW4MM_s96 $PY -u agy_exp/train_wlob4.py --name STW4MM_s96 --outdir "$OUT" \
    --cell mingru-H192-k4-c1536 $W4_COMMON \
    --odrop 0.04 --ema 0.995 --epochs 8.5 --wd 0.015 \
    --addvalid v1 --vrep 3 --teacher "$TTQU" --seed 96 --evals 2
) &
P1=$!
sleep 40

# Slot 2: Production WorldLOB4-RGLRUv4 g60 seed 197 + F-step
(
  run_w4 PW4CTM_s197 $PY -u agy_exp/train_wlob4.py --name PW4CTM_s197 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g60 $W4_COMMON \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid all --vrep 3 --subset data/subset_all.npy --teacher "$T" --seed 197 --evals 1 && \
  run_w4 PW4CTMF_s197 $PY -u agy_exp/train_wlob4.py --name PW4CTMF_s197 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g60 $W4_COMMON \
    --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 \
    --addvalid v1 --vrep 1 --validonly all --teacher "$TF" --init "$OUT/PW4CTM_s197.pt" --seed 197 --evals 1
) &
P2=$!
sleep 40

# Slot 3: High-KD-r0 (kdreg=1.5,1.0,1.0,2.0, NO sx) MinGRU students on CT + CTF (MA15CTKF_s300 + MA25CTKF_s96)
(
  run_mg MA15CTK_s300 runs/MA15CTK_s300_last.pt $PY train.py --name MA15CTK_s300 $MG_K \
    --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2 \
    --teacher "$T" --tick 3 --nb 15 --seed 300 && \
  run_mg MA15CTKF_s300 runs/MA15CTKF_s300.pt $PY train.py --name MA15CTKF_s300 $MG_K \
    --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7 \
    --teacher "$TF" --tick 3 --nb 15 --init runs/MA15CTK_s300_last.pt && \
  cp -f runs/MA15CTKF_s300.pt "$OUT/MA15CTKF_s300.pt" && \
  rm -f runs/MA15CTK_s300.pt runs/MA15CTK_s300_last.pt runs/MA15CTKF_s300_last.pt && \
  run_mg MA25CTK_s96 runs/MA25CTK_s96_last.pt $PY train.py --name MA25CTK_s96 $MG_K \
    --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2 \
    --teacher "$T" --tick 1 --nb 25 --seed 96 && \
  run_mg MA25CTKF_s96 runs/MA25CTKF_s96.pt $PY train.py --name MA25CTKF_s96 $MG_K \
    --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7 \
    --teacher "$TF" --tick 1 --nb 25 --init runs/MA25CTK_s96_last.pt && \
  cp -f runs/MA25CTKF_s96.pt "$OUT/MA25CTKF_s96.pt" && \
  rm -f runs/MA25CTK_s96.pt runs/MA25CTK_s96_last.pt runs/MA25CTKF_s96_last.pt
) &
P3=$!

FAIL=0
wait $P1 || FAIL=1
wait $P2 || FAIL=1
wait $P3 || FAIL=1

for nm in STW4M_s96 STW4MM_s96 PW4CTMF_s197 MA15CTKF_s300 MA25CTKF_s96; do
  [ -s "$OUT/${nm}.pt" ] || FAIL=1
done

if [ "$FAIL" -eq 0 ]; then
  touch "$OUT/WAVE4_S2_DONE"
  echo "WAVE4_S2_DONE $(date -u +%FT%TZ)" >> "$ST"
  echo "=== ALL WAVE 4 S2 JOBS SUCCEEDED $(date -u +%FT%TZ) ==="
  ls -lh "$OUT"/*.pt
else
  touch "$OUT/WAVE4_S2_FAIL"
  echo "WAVE4_S2_FAIL $(date -u +%FT%TZ)" >> "$ST"
  echo "=== WAVE 4 S2 HAD FAILURES $(date -u +%FT%TZ) ==="
  exit 1
fi
