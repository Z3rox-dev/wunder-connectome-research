#!/bin/bash
# 11-12 (s2, detached; sessione Claude): is there a LOCAL judge for the large tick if the control is the TRUE B recipe?
# Site: old B students (CX_QTD=0 + --sx 256,2048) beat WLOB2 on r3 by -.0023 global, while every local judge compared WLOB2 with A-recipe students (STQU/STQ0: CX_QTD=1, no slow context).
# STB_s96/s197 = STQU recipe with the B recipe inputs (CX_QTD=0 + --sx 256,2048), STS_s96 = exact decode + --sx 256,2048 (isolates the slow context). Teacher TQU, train + V1 x3, V2 never seen.
# -> logs/stb_eval.log (vs STQU, same teacher), markers logs/stb.status
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1; PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/stb.status; echo "START $(date -u +%H:%M)" >> $ST
[ -s /dev/shm/train_tchTQU.npy ] || { echo "TQU_MISSING" >> $ST; exit 1; }
K="--hid 192 --layers 2 --cell mingru-H192 --epochs 14 --bs 16 --nb 15 --chunk 1000 --lr 1e-3 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --addvalid v1 --vrep 3 --evals 2 --unmix 1 --hier 128 --sside 48 --kdreg 0.5,0.5,0.5,2 --dist 1.0 --fast 1 --graph 1 --compile 1 --sx 256,2048"
run() { CX_QTD=$3 $PY train.py --name $1 $K --teacher /dev/shm/train_tchTQU.npy --seed $2 > logs/$1.log 2>&1 || CX_QTD=$3 $PY train.py --name $1 $K --teacher /dev/shm/train_tchTQU.npy --seed $2 > logs/$1.log 2>&1; echo "$1 $(date -u +%H:%M)" >> $ST; }
run STB_s96 96 0 & sleep 60; run STB_s197 197 0 & sleep 60; run STS_s96 96 1 & wait
E=/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/eval_inp3.py
ls_ok() { for n in "$@"; do [ -f runs/$n.pt ] && echo -n "$n,"; done | sed 's/,$//'; }
{ echo "=== STB (B recipe inputs: old front-end + slow context) vs STQU (A recipe, same teacher TQU)"; CX_NOSAVEQ=1 CX_QTD=1 $PY $E $(ls_ok STQU_s96 STQU_s197 STQU_s300) $(ls_ok STB_s96 STB_s197)
  echo "=== STS (exact decode + slow context) vs STQU"; CX_NOSAVEQ=1 CX_QTD=1 $PY $E $(ls_ok STQU_s96 STQU_s197 STQU_s300) $(ls_ok STS_s96); } > logs/stb_eval.log 2>&1
echo "STB_END $(date -u +%H:%M)" >> $ST
