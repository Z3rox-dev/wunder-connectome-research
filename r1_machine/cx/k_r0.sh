#!/bin/bash
# r1 (session Fable): honest paired test of the r0 distillation weight used by agy's MA15CTK/MA25CTK (kdreg 1.5,1.0,1.0,2.0 instead of 0.5,0.5,0.5,2):
# STQUK_s96 = STQU_s96 recipe (generalist minGRU exact-decode student, teacher TQU, train + V1x3, seed 96) with only --kdreg changed.
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 CX_FASTSCAN=1 CX_QTD=1
PY=/venv/main/bin/python; ST=/workspace/cx/logs/fb_status.txt
run() { n=$1; shift; for try in 1 2 3; do grep -q "^DONE" logs/$n.log 2>/dev/null && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && return 0; echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST; done; return 1; }
K="--hid 192 --layers 2 --cell mingru-H192 --epochs 14 --bs 16 --nb 15 --chunk 1000 --lr 1e-3 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --addvalid v1 --vrep 3 --evals 2 --unmix 1 --hier 128 --sside 48 --dist 1.0 --fast 1 --graph 1 --compile 1"
echo "KR0_START $(date -u +%FT%TZ)" >> $ST
run STQUK_s96 $PY train_fb.py --name STQUK_s96 $K --kdreg 1.5,1.0,1.0,2.0 --teacher /dev/shm/tch/train_tchTQU.npy --seed 96
echo "KR0_DONE $(date -u +%FT%TZ)" >> $ST
