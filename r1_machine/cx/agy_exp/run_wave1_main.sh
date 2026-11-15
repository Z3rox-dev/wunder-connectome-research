#!/usr/bin/env bash
set -euo pipefail
export CX_EVAL_BS=16
PY=/venv/main/bin/python
OUT=/workspace/cx/agy_exp/runs
LOG=/workspace/cx/agy_exp/logs
mkdir -p "$OUT" "$LOG"

echo "WAVE1_MAIN_START $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$LOG/wave1_main.status"

$PY /workspace/cx/agy_exp/train_wlob.py \
  --name WLOB1_s96 --outdir "$OUT" --seed 96 \
  --cell mingru-H192-k4 --layers 2 --hid 192 --nb 32 --hskip 1 \
  --addvalid v1 --vrep 3 --epochs 8 --bs 16 --chunk 1000 --lr 0.001 \
  --fast 1 --graph 1 --evals 4 > "$LOG/WLOB1_s96.log" 2>&1 &
P1=$!
sleep 40

$PY /workspace/cx/agy_exp/train_wlob.py \
  --name WLOB1_s197 --outdir "$OUT" --seed 197 \
  --cell mingru-H192-k4 --layers 2 --hid 192 --nb 32 --hskip 1 \
  --addvalid v1 --vrep 3 --epochs 8 --bs 16 --chunk 1000 --lr 0.001 \
  --fast 1 --graph 1 --evals 4 > "$LOG/WLOB1_s197.log" 2>&1 &
P2=$!
sleep 40

$PY /workspace/cx/agy_exp/train_wlob.py \
  --name WLOB1_s300 --outdir "$OUT" --seed 300 \
  --cell mingru-H192-k4 --layers 2 --hid 192 --nb 32 --hskip 1 \
  --addvalid v1 --vrep 3 --epochs 8 --bs 16 --chunk 1000 --lr 0.001 \
  --fast 1 --graph 1 --evals 4 > "$LOG/WLOB1_s300.log" 2>&1 &
P3=$!

wait $P1 $P2 $P3
rm -f "$OUT"/WLOB1_s*_last.pt

echo "=== WLOB1 vs QDF (unmirrored 8ep control) ===" > "$LOG/eval_wlob1.log"
$PY /workspace/cx/agy_exp/eval_wlob.py QDF_s96,QDF_s197,QDF_s300 WLOB1_s96,WLOB1_s197,WLOB1_s300 >> "$LOG/eval_wlob1.log" 2>&1
echo "" >> "$LOG/eval_wlob1.log"
echo "=== WLOB1 vs QDFM (mirrored 8ep control) ===" >> "$LOG/eval_wlob1.log"
$PY /workspace/cx/agy_exp/eval_wlob.py QDFM_s96,QDFM_s197,QDFM_s300 WLOB1_s96,WLOB1_s197,WLOB1_s300 >> "$LOG/eval_wlob1.log" 2>&1

echo "WAVE1_MAIN_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG/wave1_main.status"
