#!/usr/bin/env bash
set -euo pipefail
cd /workspace/cx
export PYTHONPATH=/workspace/cx/agy_exp/pread_shim:/workspace/cx
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CX_EVAL_BS=12
PY=/workspace/cx_lit_dae_nov09_env/bin/python
if [ ! -x "$PY" ]; then PY=/venv/main/bin/python; fi
OUT=/dev/shm/agy_w4
LOG=/workspace/cx/agy_exp/logs
mkdir -p "$OUT" "$LOG"

echo "[$(date -u +%FT%TZ)] Starting WL4MP_s{96,197,300} (WorldLOB4-MinGRU full-prod teachers)"
$PY /workspace/cx/agy_exp/train_wlob4.py --name WL4MP_s96 --outdir "$OUT" --cell mingru-H192-k4-c1536 --layers 3 --hid 192 --um_var 3 --hzt 4,16,64,256 --epochs 7.0 --addvalid all --vrep 3 --subset data/subset_all.npy --mirror exact --pmirror 0.5 --mirreg 1,2,3 --seed 96 > "$LOG/WL4MP_s96.log" 2>&1 &
P1=$!
sleep 4
$PY /workspace/cx/agy_exp/train_wlob4.py --name WL4MP_s197 --outdir "$OUT" --cell mingru-H192-k4-c1536 --layers 3 --hid 192 --um_var 3 --hzt 4,16,64,256 --epochs 7.0 --addvalid all --vrep 3 --subset data/subset_all.npy --mirror exact --pmirror 0.5 --mirreg 1,2,3 --seed 197 > "$LOG/WL4MP_s197.log" 2>&1 &
P2=$!
sleep 4
$PY /workspace/cx/agy_exp/train_wlob4.py --name WL4MP_s300 --outdir "$OUT" --cell mingru-H192-k4-c1536 --layers 3 --hid 192 --um_var 3 --hzt 4,16,64,256 --epochs 7.0 --addvalid all --vrep 3 --subset data/subset_all.npy --mirror exact --pmirror 0.5 --mirreg 1,2,3 --seed 300 > "$LOG/WL4MP_s300.log" 2>&1 &
P3=$!
wait $P1 $P2 $P3
rm -f "$OUT"/WL4MP_s*_last.pt

echo "[$(date -u +%FT%TZ)] WL4MP_S2_DONE"
