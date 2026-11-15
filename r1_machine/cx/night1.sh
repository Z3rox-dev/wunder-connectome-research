#!/bin/bash
# r1 night queue 1 (session Fable).  Launch only after the mirror verdict (STW3M_s96 vs STW3T_s96).
#  N1 production, second seeds of the mirror-distilled WorldLOB students (same seeds as Claude-1's PW3CT_s197 / PW2CT_s300): PW3CTM_s197 -> PW3CTMF_s197, PW2CTM_s300 -> PW2CTMF_s300
#  N2 honest replicate: STW3M_s197 (vs STW3T_s197)
#  N3 honest r0 test: STQUK_s96 = STQU recipe (minGRU, teacher TQU) with kdreg 1.5,0.5,0.5,2 (KD weight on r0 x3) vs STQU_s96
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 CX_FASTSCAN=1 WLOB_STALE2=0
PY=/venv/main/bin/python; OUT=/workspace/cx/runs_h; OUTP=/workspace/cx/runs_p; ST=/workspace/cx/logs/fb_status.txt
until grep -q '^W2_DONE\|^W2_FAIL' $ST 2>/dev/null; do sleep 30; done
echo "N1_START $(date -u +%FT%TZ)" >> $ST
run() { n=$1; shift; for try in 1 2 3; do grep -q "^DONE" logs/$n.log 2>/dev/null && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && return 0; echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST; done; return 1; }
W3="--cell rglru-H192-k4-c1536 --um_var 3 --hz 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
T=/dev/shm/tch/train_tchCT.npy; TF=/dev/shm/tch/train_tchCTF.npy; TQ=/dev/shm/tch/train_tchTQU.npy
( run PW3CTM_s197 $PY agy_exp/train_wlob3_fb.py --name PW3CTM_s197 --outdir $OUTP $W3 --odrop 0.04 --epochs 8 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T $MIR --seed 197 --evals 1 \
  && run PW3CTMF_s197 $PY agy_exp/train_wlob3_fb.py --name PW3CTMF_s197 --outdir $OUTP $W3 --odrop 0.03 --ema 0.98 --epochs 3 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --init $OUTP/PW3CTM_s197.pt --seed 197 --evals 1 ) &
sleep 60
( run PW2CTM_s300 $PY agy_exp/train_wlob2.py --name PW2CTM_s300 --outdir $OUTP --odrop 0.04 --epochs 9.5 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T --kd 30 --kdreg 1.0,0.75,0.75,2.0 $MIR --seed 300 --evals 2 \
  && run PW2CTMF_s300 $PY agy_exp/train_wlob2.py --name PW2CTMF_s300 --outdir $OUTP --odrop 0.03 --ema 0.98 --epochs 3 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --kd 30 --kdreg 1.0,0.75,0.75,2.0 --init $OUTP/PW2CTM_s300.pt --seed 300 --evals 1 ) &
sleep 60
( run STW3M_s197 $PY agy_exp/train_wlob3_fb.py --name STW3M_s197 --outdir $OUT $W3 --odrop 0.04 --epochs 8 --wd 0.015 --addvalid v1 --vrep 3 --teacher $TQ $MIR --seed 197 --evals 4 ) &
wait
echo "N1_DONE $(date -u +%FT%TZ)" >> $ST
