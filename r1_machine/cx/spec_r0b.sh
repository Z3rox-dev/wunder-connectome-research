#!/bin/bash
# r1 (session Fable): cheap r0-only student sweep (each run ~10-15 min): the r0 specialist (1/8 of the data) equals the generalist on r0,
# so the recipe of the r0 students can be explored quickly.  Teacher TQU, train(r0) + V1(r0)x3, seed 96, judged on r0 of V2 against STQR0_s96 / STQU_s96.
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 CX_FASTSCAN=1 CX_QTD=1
PY=/venv/main/bin/python; ST=/workspace/cx/logs/fb_status.txt
until grep -q "^SPEC_R0_DONE" $ST; do sleep 20; done
run() { n=$1; shift; for try in 1 2; do grep -q "^DONE" logs/$n.log 2>/dev/null && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && return 0; echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST; done; return 1; }
B="--layers 2 --bs 16 --nb 15 --chunk 1000 --lr 1e-3 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --addvalid v1 --vrep 3 --evals 2 --unmix 1 --hier 128 --sside 48 --dist 1.0 --fast 1 --graph 1 --compile 1 --regime 0.125 --teacher /dev/shm/tch/train_tchTQU.npy --seed 96"
run STQR0K2_s96 $PY train_fb.py --name STQR0K2_s96 --hid 192 --cell mingru-H192 --epochs 14 --kd 30 --kdreg 1,1,1,1 $B       # KD weight on r0 x2 (30 instead of 15)
run STQR0K4_s96 $PY train_fb.py --name STQR0K4_s96 --hid 192 --cell mingru-H192 --epochs 14 --kd 30 --kdreg 2,2,2,2 $B       # x4 (60)
run STQR0Kh_s96 $PY train_fb.py --name STQR0Kh_s96 --hid 192 --cell mingru-H192 --epochs 14 --kd 30 --kdreg 0.2,0.2,0.2,0.2 $B   # x0.4 (6)
run STQR0W_s96 $PY train_fb.py --name STQR0W_s96 --hid 256 --cell mingru-H256 --epochs 14 --kd 30 --kdreg 0.5,0.5,0.5,2 $B    # wider
echo "SPEC_R0B_DONE $(date -u +%FT%TZ)" >> $ST
