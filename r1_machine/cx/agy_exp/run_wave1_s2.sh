#!/usr/bin/env bash
set -euo pipefail
export CX_EVAL_BS=16
PY=/workspace/cx_lit_dae_nov09_env/bin/python
OUT=/dev/shm/agy_r2
mkdir -p "$OUT"

echo "WAVE1_S2_START $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/wave1_s2.status"

$PY /workspace/cx/agy_exp/train_wlob.py \
  --name WLOBRG3_s96 --outdir "$OUT" --seed 96 \
  --cell rglru-H256-k4 --layers 3 --hid 192 --nb 32 --hskip 1 \
  --addvalid v1 --vrep 3 --epochs 8 --bs 16 --chunk 1000 --lr 0.001 \
  --fast 1 --graph 1 --evals 4 > "$OUT/WLOBRG3_s96.log" 2>&1 &
P1=$!
sleep 40

$PY /workspace/cx/agy_exp/train_wlob.py \
  --name WLOBRG3_s197 --outdir "$OUT" --seed 197 \
  --cell rglru-H256-k4 --layers 3 --hid 192 --nb 32 --hskip 1 \
  --addvalid v1 --vrep 3 --epochs 8 --bs 16 --chunk 1000 --lr 0.001 \
  --fast 1 --graph 1 --evals 4 > "$OUT/WLOBRG3_s197.log" 2>&1 &
P2=$!
sleep 40

$PY /workspace/cx/agy_exp/train_wlob.py \
  --name WLOBRG3_s300 --outdir "$OUT" --seed 300 \
  --cell rglru-H256-k4 --layers 3 --hid 192 --nb 32 --hskip 1 \
  --addvalid v1 --vrep 3 --epochs 8 --bs 16 --chunk 1000 --lr 0.001 \
  --fast 1 --graph 1 --evals 4 > "$OUT/WLOBRG3_s300.log" 2>&1 &
P3=$!

wait $P1 $P2 $P3
rm -f "$OUT"/WLOBRG3_s*_last.pt

echo "WAVE1_S2_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/wave1_s2.status"
