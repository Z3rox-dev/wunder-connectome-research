#!/bin/bash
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
T=/dev/shm/agy_ct4/train_tchCT4.npy

[ -s "$T" ] || { echo "MISSING $T"; exit 1; }
[ -s "/dev/shm/agy_ct4/valid_tchCT4.npy" ] || { echo "MISSING valid_tchCT4.npy"; exit 1; }

echo "[START] STW5CT4N_s96 $(date -u +%FT%TZ)"
$PY -u agy_exp/train_wlob5.py --name STW5CT4N_s96 --outdir "$OUT" \
  --cell rglru-H192-k4-c1536-g80 --layers 3 --hid 192 --epochs 8.0 \
  --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 \
  --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 \
  --kd 30 --kdreg 1.0,0.75,0.75,2.0 \
  --save_all_evals 0 --mirror "" \
  --odrop 0.04 --ema 0.995 --wd 0.015 \
  --addvalid "" --vrep 0 --subset "" \
  --teacher "$T" --seed 96 --evals 2 > "$LOG/STW5CT4N_s96.log" 2>&1

grep -q "^DONE" "$LOG/STW5CT4N_s96.log" && [ -s "$OUT/STW5CT4N_s96.pt" ]

$PY agy_exp/patch_ro.py "$OUT/STW5CT4N_s96.pt" "$OUT/STW5CT4N_s96_ro.pt" W:0=0.0 W:1=0.0 W:2=0.0 W:3=0.85
$PY -u agy_exp/infer_hold_agy.py \
  STW5CT4N_s96="$OUT/STW5CT4N_s96.pt" \
  STW5CT4N_s96_ro="$OUT/STW5CT4N_s96_ro.pt"

$PY -u agy_exp/fx_hj.py \
  T_STW5N_s96 T_STW5T_s96_ro T_STW5CT4N_s96 T_STW5CT4N_s96_ro \
  CT4_DIST_GLA=T_STW5CT4N_s96_ro:0.55+T_STW5GT_s96_ro:0.45 \
  CT4_LAB_GLA=T_STW5CT4N_s96_ro:0.55+T_WLOB5GST_s300_ro:0.45 \
  CT4_LAB_RG=T_STW5CT4N_s96_ro:0.55+T_WLOB5ST_s300:0.45 \
  > "$LOG/eval_hold_stw5ct4n.log" 2>&1

echo "=== STW5CT4N_MAIN_DONE $(date -u +%FT%TZ) ==="
