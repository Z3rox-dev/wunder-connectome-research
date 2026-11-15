#!/bin/bash
set -e
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1

PY=/venv/main/bin/python
OUT=/workspace/cx/agy_exp/runs
LOG=/workspace/cx/agy_exp/logs
TF=/dev/shm/agy_ct4/train_tchCT4F.npy
VTF=/dev/shm/agy_ct4/valid_tchCT4F.npy

ln -sf /dev/shm/agy_ct4/train_tchCT4.npy "$TF"
[ -e "$TF" ] && [ -s "$VTF" ] || { echo "MISSING TF/VTF"; exit 1; }

run_f() {
  local nm=$1 cell=$2 init=$3 seed=$4
  if grep -q "^DONE" "$LOG/${nm}.log" 2>/dev/null && [ -s "$OUT/${nm}.pt" ]; then
    echo "[SKIP] ${nm} already DONE"
    return 0
  fi
  echo "[START] ${nm} $(date -u +%FT%TZ)"
  $PY -u agy_exp/train_wlob5.py --name "${nm}" --outdir "$OUT" \
    --cell "${cell}" --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 \
    --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 \
    --odrop 0.03 --ema 0.98 --epochs 3.0 --bs 16 --chunk 1000 --lr 2e-4 --wd 0.01 \
    --validonly all --vrep 1 --teacher "$TF" --mirror "" --evals 1 --save_all_evals 0 --graph 1 \
    --init "$init" --seed "$seed" > "$LOG/${nm}.log" 2>&1
  grep -q "^DONE" "$LOG/${nm}.log" && [ -s "$OUT/${nm}.pt" ] || { echo "[FAIL] ${nm}"; return 1; }
  echo "[DONE] ${nm} $(date -u +%FT%TZ)"
}

run_f PW5CT4F_s96  rglru-H192-k4-c1536-g80 "$OUT/PW5CT4_s96.pt"  96
run_f PW5CT4F_s300 rglru-H192-k4-c1536-g60 "$OUT/PW5CT4_s300.pt" 300
echo "=== CT4F_MAIN_DONE $(date -u +%FT%TZ) ==="
