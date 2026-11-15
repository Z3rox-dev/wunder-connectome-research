#!/bin/bash
# r1 wave 2 (session Fable): honest CT analog.  1) build CTh (honest cell-conditional teacher)  2) students, train + V1x3, seed 96:
#   STW3H_s96  = WL3HZ student from CTh             (vs STW3T_s96, teacher TQU)
#   STMAH_s96  = minGRU exact-decode student (STQU recipe) from CTh   (vs STQU_s96, teacher TQU)  -> does the student absorb the r0 gain of the CT teacher?
#   STMAW_s96  = same minGRU student from SUh = honest analog of agy's SUPA (constant 30% WorldLOB on r0) = what RT98's r0 students got
#   STW3M_s96  = STW3T_s96 (teacher TQU) + exact bid/ask mirror in the distillation (r1-r3 only; teacher targets flipped): WL students never serve r0, so the old r0 objection does not apply
#   STW2X_s96  = STW2C_s96 (WL2, teacher TQU) + the same mirror in the distillation
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 CX_FASTSCAN=1
PY=/venv/main/bin/python; OUT=/workspace/cx/runs_h; ST=/workspace/cx/logs/fb_status.txt
until grep -q "^W1_" $ST 2>/dev/null && [ "$(grep -c '^W1_DONE\|^W1_FAIL' $ST)" -ge 1 ]; do sleep 20; done
echo "W2_CTH_START $(date -u +%FT%TZ)" >> $ST
[ -f /dev/shm/tch/train_tchCTh.npy ] || $PY build_cth.py > logs/build_cth.log 2>&1
grep -q CTH_READY logs/build_cth.log || { echo "W2_FAIL cth $(date -u +%FT%TZ)" >> $ST; exit 1; }
echo "W2_START $(date -u +%FT%TZ)" >> $ST
run() { n=$1; shift; for try in 1 2 3; do grep -q "^DONE" logs/$n.log 2>/dev/null && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && return 0; echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST; done; return 1; }
W3="--cell rglru-H192-k4-c1536 --um_var 3 --hz 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
K="--hid 192 --layers 2 --cell mingru-H192 --epochs 14 --bs 16 --nb 15 --chunk 1000 --lr 1e-3 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --addvalid v1 --vrep 3 --evals 2 --unmix 1 --hier 128 --sside 48 --kdreg 0.5,0.5,0.5,2 --dist 1.0 --fast 1 --graph 1 --compile 1"
T=/dev/shm/tch/train_tchCTh.npy
( run STW3H_s96 $PY agy_exp/train_wlob3_fb.py --name STW3H_s96 --outdir $OUT $W3 --odrop 0.04 --epochs 8 --wd 0.015 --addvalid v1 --vrep 3 --teacher $T --seed 96 --evals 4 ) &
sleep 60
( export CX_QTD=1; run STMAH_s96 $PY train_fb.py --name STMAH_s96 $K --teacher $T --seed 96 ) &
sleep 60
( run STW3M_s96 $PY agy_exp/train_wlob3_fb.py --name STW3M_s96 --outdir $OUT $W3 --odrop 0.04 --epochs 8 --wd 0.015 --addvalid v1 --vrep 3 --teacher /dev/shm/tch/train_tchTQU.npy --mirror exact --pmirror 0.5 --mirreg 1,2,3 --seed 96 --evals 4 ) &
sleep 60
( export WLOB_STALE2=0; run STW2X_s96 $PY agy_exp/train_wlob2.py --name STW2X_s96 --outdir $OUT --odrop 0.04 --epochs 9.5 --wd 0.015 --addvalid v1 --vrep 3 --teacher /dev/shm/tch/train_tchTQU.npy --kd 30 --kdreg 1.0,0.75,0.75,2.0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --seed 96 --evals 4 ) &
wait
echo "W2_DONE $(date -u +%FT%TZ)" >> $ST
