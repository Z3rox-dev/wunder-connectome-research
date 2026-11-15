#!/bin/bash
# r1 (session Fable): r0-specialist LABEL members (QD recipe, kd 0, train only, --regime 0.125): are generalist members needed for r0, or can the r0 teacher be built from cheap specialists?
# judged out of period on the r0 sequences of ALL valid against the generalists QD_s300/400/500.
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 CX_FASTSCAN=1 CX_QTD=1
PY=/venv/main/bin/python; ST=/workspace/cx/logs/fb_status.txt
until grep -q "^SPEC_R0B_DONE" $ST; do sleep 20; done
run() { n=$1; shift; for try in 1 2; do grep -q "^DONE" logs/$n.log 2>/dev/null && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && return 0; echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST; done; return 1; }
K="--addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --kd 0 --unmix 1 --sside 48 --hier 128 --lr 1e-3 --dist 1.0 --fast 1 --graph 1 --maskw data/train_pm.npy --evals 4 --regime 0.125"
run LQR0_s300 $PY train_fb.py --name LQR0_s300 $K --epochs 8 --seed 300
run LQR0L_s300 $PY train_fb.py --name LQR0L_s300 $K --epochs 24 --seed 300
run LQR0_s400 $PY train_fb.py --name LQR0_s400 $K --epochs 8 --seed 400
echo "SPEC_R0C_DONE $(date -u +%FT%TZ)" >> $ST
