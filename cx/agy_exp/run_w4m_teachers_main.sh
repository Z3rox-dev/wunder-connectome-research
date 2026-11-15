#!/usr/bin/env bash
set -euo pipefail
cd /workspace/cx
export PYTHONPATH=/workspace/cx/agy_exp/pread_shim:/workspace/cx
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CX_EVAL_BS=12
PY=/venv/main/bin/python
OUT=/workspace/cx/agy_exp/runs
LOG=/workspace/cx/agy_exp/logs
mkdir -p "$OUT" "$LOG"

echo "[$(date -u +%FT%TZ)] Starting WL4MV1_s{96,197,300} (WorldLOB4-MinGRU V1-fold teachers)"
$PY /workspace/cx/agy_exp/train_wlob4.py --name WL4MV1_s96 --outdir "$OUT" --cell mingru-H192-k4-c1536 --layers 3 --hid 192 --um_var 3 --hzt 4,16,64,256 --epochs 7.0 --addvalid v1 --vrep 3 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --seed 96 > "$LOG/WL4MV1_s96.log" 2>&1 &
P1=$!
sleep 4
$PY /workspace/cx/agy_exp/train_wlob4.py --name WL4MV1_s197 --outdir "$OUT" --cell mingru-H192-k4-c1536 --layers 3 --hid 192 --um_var 3 --hzt 4,16,64,256 --epochs 7.0 --addvalid v1 --vrep 3 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --seed 197 > "$LOG/WL4MV1_s197.log" 2>&1 &
P2=$!
sleep 4
$PY /workspace/cx/agy_exp/train_wlob4.py --name WL4MV1_s300 --outdir "$OUT" --cell mingru-H192-k4-c1536 --layers 3 --hid 192 --um_var 3 --hzt 4,16,64,256 --epochs 7.0 --addvalid v1 --vrep 3 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --seed 300 > "$LOG/WL4MV1_s300.log" 2>&1 &
P3=$!
wait $P1 $P2 $P3
rm -f "$OUT"/WL4MV1_s*_last.pt

echo "[$(date -u +%FT%TZ)] Starting WL4MV2_s{96,197,300} (WorldLOB4-MinGRU V2-fold teachers)"
$PY /workspace/cx/agy_exp/train_wlob4.py --name WL4MV2_s96 --outdir "$OUT" --cell mingru-H192-k4-c1536 --layers 3 --hid 192 --um_var 3 --hzt 4,16,64,256 --epochs 7.0 --addvalid v2 --vrep 3 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --seed 96 > "$LOG/WL4MV2_s96.log" 2>&1 &
P4=$!
sleep 4
$PY /workspace/cx/agy_exp/train_wlob4.py --name WL4MV2_s197 --outdir "$OUT" --cell mingru-H192-k4-c1536 --layers 3 --hid 192 --um_var 3 --hzt 4,16,64,256 --epochs 7.0 --addvalid v2 --vrep 3 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --seed 197 > "$LOG/WL4MV2_s197.log" 2>&1 &
P5=$!
sleep 4
$PY /workspace/cx/agy_exp/train_wlob4.py --name WL4MV2_s300 --outdir "$OUT" --cell mingru-H192-k4-c1536 --layers 3 --hid 192 --um_var 3 --hzt 4,16,64,256 --epochs 7.0 --addvalid v2 --vrep 3 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --seed 300 > "$LOG/WL4MV2_s300.log" 2>&1 &
P6=$!
wait $P4 $P5 $P6
rm -f "$OUT"/WL4MV2_s*_last.pt

echo "[$(date -u +%FT%TZ)] WL4MV1_V2_MAIN_DONE"
