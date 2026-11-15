#!/bin/bash
# r1 (session Fable): REGIME-SPECIALIST minGRU student for r0 (the MA students serve only r0 since RT93, yet they are trained on all regimes with kdreg .5,.5,.5,2).
# honest paired test, teacher TQU, train + V1x3 restricted to r0 (--regime 0.125), seed 96: STQR0_s96 (14 epochs) and STQR0L_s96 (28 epochs) vs STQU_s96 on r0 of V2.
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 CX_FASTSCAN=1 CX_QTD=1
PY=/venv/main/bin/python; ST=/workspace/cx/logs/fb_status.txt
run() { n=$1; shift; for try in 1 2 3; do grep -q "^DONE" logs/$n.log 2>/dev/null && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && return 0; echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST; done; return 1; }
K="--hid 192 --layers 2 --cell mingru-H192 --bs 16 --nb 15 --chunk 1000 --lr 1e-3 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --addvalid v1 --vrep 3 --evals 2 --unmix 1 --hier 128 --sside 48 --kdreg 0.5,0.5,0.5,2 --dist 1.0 --fast 1 --graph 1 --compile 1"
echo "SPEC_R0_START $(date -u +%FT%TZ)" >> $ST
run STQR0_s96 $PY train_fb.py --name STQR0_s96 $K --epochs 14 --regime 0.125 --teacher /dev/shm/tch/train_tchTQU.npy --seed 96
run STQR0L_s96 $PY train_fb.py --name STQR0L_s96 $K --epochs 28 --regime 0.125 --teacher /dev/shm/tch/train_tchTQU.npy --seed 96
echo "SPEC_R0_DONE $(date -u +%FT%TZ)" >> $ST
