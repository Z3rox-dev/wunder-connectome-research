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
OOF_DIR=/dev/shm/agy_ct5
FDIR=/workspace/cx/data/ct5_folds
T4=/dev/shm/agy_ct4/train_tchCT4.npy

mkdir -p "$OUT" "$LOG"
for k in 0 1 2 3; do
  [ -s "$FDIR/tr_comp_${k}.npy" ] || { echo "MISSING tr_comp_${k}.npy"; exit 1; }
  [ -s "$FDIR/tr_val_${k}.npy" ] || { echo "MISSING tr_val_${k}.npy"; exit 1; }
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

if [ ! -s "$LOG/eval_hold_stw5gct4n.log" ]; then
  [ -s "$T4" ] || { echo "MISSING $T4"; exit 1; }
  [ -s "/dev/shm/agy_ct4/valid_tchCT4.npy" ] || { echo "MISSING valid_tchCT4.npy"; exit 1; }
  run_job STW5GCT4N_s197 $PY -u agy_exp/train_wlob5.py --name STW5GCT4N_s197 --outdir "$OUT" \
    --cell gla-H6-k8-d32-c1536-g60 --layers 3 --hid 192 --epochs 8.0 \
    --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 \
    --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 \
    --kd 30 --kdreg 1.0,0.75,0.75,2.0 \
    --save_all_evals 0 --mirror "" \
    --odrop 0.04 --ema 0.995 --wd 0.015 \
    --addvalid "" --vrep 0 --subset "" \
    --teacher "$T4" --seed 197 --evals 1
  $PY agy_exp/patch_ro.py "$OUT/STW5GCT4N_s197.pt" "$OUT/STW5GCT4N_s197_ro.pt" W:0=0.0 W:1=0.0 W:2=0.0 W:3=0.85
  $PY -u agy_exp/infer_hold_agy.py \
    STW5GCT4N_s197="$OUT/STW5GCT4N_s197.pt" \
    STW5GCT4N_s197_ro="$OUT/STW5GCT4N_s197_ro.pt"
  $PY -u agy_exp/fx_hj.py \
    T_STW5N_s96 T_STW5CT4N_s96_ro T_STW5GCT4N_s197 T_STW5GCT4N_s197_ro \
    CT4_RG_GLA=T_STW5CT4N_s96_ro:0.55+T_STW5GCT4N_s197_ro:0.45 \
    CT4_3NET=T_STW5CT4N_s96_ro:0.40+T_STW5GCT4N_s197_ro:0.35+T_WLOB5GST_s300_ro:0.25 \
    > "$LOG/eval_hold_stw5gct4n.log" 2>&1
  echo "[EVAL] eval_hold_stw5gct4n.log saved"
fi

[ -s "$LOG/eval_hold_stw5gct4n.log" ] || { echo "MISSING eval_hold_stw5gct4n.log"; exit 1; }
rm -rf /dev/shm/agy_ct4
mkdir -p "$OOF_DIR"
df -h / /dev/shm

MEM_COMMON="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --odrop 0.06 --ema 0.995 --epochs 7.5 --wd 0.02 --kd 0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --vrep 1 --evals 1 --save_all_evals 0"

run_job OOF5R_f0 $PY -u agy_exp/train_wlob5.py --name OOF5R_f0 --outdir "$OUT" \
  --cell rglru-H192-k4-c1536-g80 $MEM_COMMON --addvalid v1 --subset "$FDIR/tr_comp_0.npy" --seed 96

run_job OOF5R_f1 $PY -u agy_exp/train_wlob5.py --name OOF5R_f1 --outdir "$OUT" \
  --cell rglru-H192-k4-c1536-g60 $MEM_COMMON --addvalid v1 --subset "$FDIR/tr_comp_1.npy" --seed 197

run_job OOF5R_f2 $PY -u agy_exp/train_wlob5.py --name OOF5R_f2 --outdir "$OUT" \
  --cell rglru-H192-k4-c1536-g80 $MEM_COMMON --addvalid v2 --subset "$FDIR/tr_comp_2.npy" --seed 300

run_job OOF5R_f3 $PY -u agy_exp/train_wlob5.py --name OOF5R_f3 --outdir "$OUT" \
  --cell rglru-H192-k4-c1536-g60 $MEM_COMMON --addvalid v2 --subset "$FDIR/tr_comp_3.npy" --seed 400

echo "[START] infer_oof5_rg $(date -u +%FT%TZ)"
$PY -u agy_exp/build_ct5_oof.py infer --arch rg --rundir "$OUT" --folddir "$FDIR" --outdir "$OOF_DIR" > "$LOG/infer_oof5_rg.log" 2>&1
grep -q "^INFER_CT5_OOF_DONE rg" "$LOG/infer_oof5_rg.log"

echo "=== CT5_OOF_MAIN_DONE $(date -u +%FT%TZ) ==="
