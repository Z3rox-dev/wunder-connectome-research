#!/bin/bash
# r1 wave 1 (session Fable): honest in-period WL3HZ students (train + V1x3, teacher TQU, never see V2)
#  STW3T_s96 / STW3T_s197 = recipe PW3A;  STW3Q_s96 = same seed 96 + quiet-cell weights WL_QW=300:3,1000:5
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16
PY=/venv/main/bin/python; OUT=/workspace/cx/runs_h; ST=/workspace/cx/logs/fb_status.txt; mkdir -p logs $OUT
W3="--cell rglru-H192-k4-c1536 --um_var 3 --hz 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
run() {  # name, env-prefix handled by caller
  n=$1; shift
  for try in 1 2 3; do
    grep -q "^DONE" logs/$n.log 2>/dev/null && return 0
    "$@" > logs/$n.log 2>&1
    grep -q "^DONE" logs/$n.log && return 0
    echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST
  done
  return 1
}
echo "W1_START $(date -u +%FT%TZ)" >> $ST
( run STW3T_s96 $PY agy_exp/train_wlob3_fb.py --name STW3T_s96 --outdir $OUT $W3 --odrop 0.04 --epochs 8 --wd 0.015 --addvalid v1 --vrep 3 --teacher /dev/shm/tch/train_tchTQU.npy --seed 96 --evals 4 ) &
sleep 60
( export WL_QW=300:3,1000:5; run STW3Q_s96 $PY agy_exp/train_wlob3_fb.py --name STW3Q_s96 --outdir $OUT $W3 --odrop 0.04 --epochs 8 --wd 0.015 --addvalid v1 --vrep 3 --teacher /dev/shm/tch/train_tchTQU.npy --seed 96 --evals 4 ) &
sleep 60
( run STW3T_s197 $PY agy_exp/train_wlob3_fb.py --name STW3T_s197 --outdir $OUT $W3 --odrop 0.04 --epochs 8 --wd 0.015 --addvalid v1 --vrep 3 --teacher /dev/shm/tch/train_tchTQU.npy --seed 197 --evals 4 ) &
wait
ok=1; for n in STW3T_s96 STW3Q_s96 STW3T_s197; do grep -q "^DONE" logs/$n.log || ok=0; done
[ $ok = 1 ] && echo "W1_DONE $(date -u +%FT%TZ)" >> $ST || echo "W1_FAIL $(date -u +%FT%TZ)" >> $ST
