#!/bin/bash
# r1 wave 2 (session Fable): BID/ASK MIRROR IN THE DISTILLATION OF THE WorldLOB STUDENTS (they serve r1-r3 only; r0 has its own minGRU students,
# so the r0 damage that closed "mirror in students" on 11-11 (STQR: r1 +.0013, r2 +.0014, r3 +.0043, r0 -.0021) no longer applies).
#   production (teacher CT of Claude-1, train + all valid x3, then F-step with CTF, same recipe/seeds as PW3CT_s96 / PW2CT_s197 + mirror):
#       PW3CTM_s96 -> PW3CTMF_s96 ;  PW2CTM_s197 -> PW2CTMF_s197
#   honest paired tests (teacher TQU, train + V1x3, seed 96; V2 never seen):  STW3M_s96 vs STW3T_s96 ;  STW2X_s96 vs STW2C_s96
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 CX_FASTSCAN=1 WLOB_STALE2=0
PY=/venv/main/bin/python; OUT=/workspace/cx/runs_h; OUTP=/workspace/cx/runs_p; ST=/workspace/cx/logs/fb_status.txt; mkdir -p $OUTP
until grep -q '^W1_DONE\|^W1_FAIL' $ST 2>/dev/null; do sleep 20; done
sleep 150      # let the wave-1 inference (post_w1.sh) leave the GPU before graph-mode trainings start
echo "W2_START $(date -u +%FT%TZ)" >> $ST
run() { n=$1; shift; for try in 1 2 3; do grep -q "^DONE" logs/$n.log 2>/dev/null && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && return 0; echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST; done; return 1; }
W3="--cell rglru-H192-k4-c1536 --um_var 3 --hz 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
T=/dev/shm/tch/train_tchCT.npy; TF=/dev/shm/tch/train_tchCTF.npy; TQ=/dev/shm/tch/train_tchTQU.npy
[ -f $TF ] || $PY -c "import numpy as np; np.save('$TF', np.zeros(1, np.float16))"
( run PW3CTM_s96 $PY agy_exp/train_wlob3_fb.py --name PW3CTM_s96 --outdir $OUTP $W3 --odrop 0.04 --epochs 8 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T $MIR --seed 96 --evals 1 \
  && run PW3CTMF_s96 $PY agy_exp/train_wlob3_fb.py --name PW3CTMF_s96 --outdir $OUTP $W3 --odrop 0.03 --ema 0.98 --epochs 3 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --init $OUTP/PW3CTM_s96.pt --seed 96 --evals 1 ) &
sleep 60
( run PW2CTM_s197 $PY agy_exp/train_wlob2.py --name PW2CTM_s197 --outdir $OUTP --odrop 0.04 --epochs 9.5 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T --kd 30 --kdreg 1.0,0.75,0.75,2.0 $MIR --seed 197 --evals 2 \
  && run PW2CTMF_s197 $PY agy_exp/train_wlob2.py --name PW2CTMF_s197 --outdir $OUTP --odrop 0.03 --ema 0.98 --epochs 3 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --kd 30 --kdreg 1.0,0.75,0.75,2.0 --init $OUTP/PW2CTM_s197.pt --seed 197 --evals 1 ) &
sleep 60
( run STW3M_s96 $PY agy_exp/train_wlob3_fb.py --name STW3M_s96 --outdir $OUT $W3 --odrop 0.04 --epochs 8 --wd 0.015 --addvalid v1 --vrep 3 --teacher $TQ $MIR --seed 96 --evals 4 ) &
sleep 60
( run STW2X_s96 $PY agy_exp/train_wlob2.py --name STW2X_s96 --outdir $OUT --odrop 0.04 --epochs 9.5 --wd 0.015 --addvalid v1 --vrep 3 --teacher $TQ --kd 30 --kdreg 1.0,0.75,0.75,2.0 $MIR --seed 96 --evals 4 ) &
wait
ok=1; for n in PW3CTMF_s96 PW2CTMF_s197 STW3M_s96 STW2X_s96; do grep -q "^DONE" logs/$n.log || ok=0; done
[ $ok = 1 ] && echo "W2_DONE $(date -u +%FT%TZ)" >> $ST || echo "W2_FAIL $(date -u +%FT%TZ)" >> $ST
