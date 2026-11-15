#!/bin/bash
set -e
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1

PY=/venv/main/bin/python
OUT=/workspace/cx/agy_exp/runs
LOG=/workspace/cx/agy_exp/logs
T=/dev/shm/agy_ct4/train_tchCT4.npy
VT=/dev/shm/agy_ct4/valid_tchCT4.npy
TF=/dev/shm/agy_ct4/train_tchCT4F.npy
VTF=/dev/shm/agy_ct4/valid_tchCT4F.npy

[ -s "$T" ] && [ -s "$VT" ] && [ -s "$VTF" ] || { echo "MISSING CT4/CT4F teachers"; exit 1; }
ln -sf "$T" "$TF"

if ! (grep -q "^DONE" "$LOG/PW5CT4M_s96.log" 2>/dev/null && [ -s "$OUT/PW5CT4M_s96.pt" ]); then
  echo "[START] PW5CT4M_s96 $(date -u +%FT%TZ)"
  $PY -u agy_exp/train_wlob5.py --name PW5CT4M_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 \
    --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --bs 16 --chunk 1000 --lr 1e-3 --wd 0.015 \
    --addvalid all --vrep 3 --subset data/subset_all.npy --teacher "$T" \
    --mirror exact --pmirror 0.5 --mirreg 1,2,3 --seed 96 --evals 1 --save_all_evals 0 --graph 1 \
    > "$LOG/PW5CT4M_s96.log" 2>&1
  grep -q "^DONE" "$LOG/PW5CT4M_s96.log" && [ -s "$OUT/PW5CT4M_s96.pt" ] || { echo "[FAIL] PW5CT4M_s96"; exit 1; }
  echo "[DONE] PW5CT4M_s96 $(date -u +%FT%TZ)"
else
  echo "[SKIP] PW5CT4M_s96 already DONE"
fi

if ! (grep -q "^DONE" "$LOG/PW5CT4MF_s96.log" 2>/dev/null && [ -s "$OUT/PW5CT4MF_s96.pt" ]); then
  echo "[START] PW5CT4MF_s96 $(date -u +%FT%TZ)"
  $PY -u agy_exp/train_wlob5.py --name PW5CT4MF_s96 --outdir "$OUT" \
    --cell rglru-H192-k4-c1536-g80 --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 \
    --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 \
    --odrop 0.03 --ema 0.98 --epochs 3.0 --bs 16 --chunk 1000 --lr 2e-4 --wd 0.01 \
    --validonly all --vrep 1 --teacher "$TF" \
    --mirror exact --pmirror 0.5 --mirreg 1,2,3 --init "$OUT/PW5CT4M_s96.pt" \
    --seed 96 --evals 1 --save_all_evals 0 --graph 1 \
    > "$LOG/PW5CT4MF_s96.log" 2>&1
  grep -q "^DONE" "$LOG/PW5CT4MF_s96.log" && [ -s "$OUT/PW5CT4MF_s96.pt" ] || { echo "[FAIL] PW5CT4MF_s96"; exit 1; }
  echo "[DONE] PW5CT4MF_s96 $(date -u +%FT%TZ)"
else
  echo "[SKIP] PW5CT4MF_s96 already DONE"
fi

rm -f "$OUT/PW5CT4M_s96.pt"
echo "=== CT4M_MAIN_DONE $(date -u +%FT%TZ) ==="
