#!/bin/bash
# r1 night round 2 (starts by itself when round 1 has finished): PRODUCTION unmirrored WorldLOB5 students WITHOUT the F step, recipe of PW5CT3_s197
#   PW5CT3_s96   : second seed (teacher CT3)
#   PW5W5_s197   : teacher = mean of the WL5P production members only (train_w5 / valid_w5)
#   PW5CT3N_s197 : teacher CT3, no valid sequences in training (train only)
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
PY=/venv/main/bin/python; OUTP=/workspace/cx/runs_p; LOG=logs/fx_night2.log
st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
# wait for round 1: its DONE line, or no round-1 trainer alive for 3 checks in a row (stall / crash guard)
miss=0
while ! grep -q "^NIGHT1_DONE" logs/fx_night1.log 2>/dev/null; do
  n=$(ps -eo args | grep "train_wlob5.py --name STW5" | grep -v grep | wc -l)
  if [ "$n" -eq 0 ]; then miss=$((miss+1)); else miss=0; fi
  [ $miss -ge 3 ] && { st "NIGHT2_NOTE round 1 not marked done but no trainer alive"; break; }
  sleep 60
done
# honest tables of round 1
$PY fx_hj.py T_STW5T_s96 T_STW5N_s96 T_STW5K10_s96 T_STW5K0_s96 T_STW5T_s197 > logs/fx_night1_hj.log 2>&1
$PY cells.py 0,1,2,3 STW5T_s96 STW5N_s96 STW5K10_s96 STW5K0_s96 > logs/fx_night1_v2.log 2>&1
st NIGHT2_START
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
C="--cell rglru-H192-k4-c1536-g60 $W5 --mirror \"\" --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 --evals 1 --outdir $OUTP"
run() { n=$1; shift
  for try in 1 2; do
    grep -q "^DONE" logs/$n.log 2>/dev/null && [ -s $OUTP/$n.pt ] && break
    eval "$PY -u agy_exp/train_wlob5.py --name $n $C $@" > logs/$n.log 2>&1
  done
  if grep -q "^DONE" logs/$n.log && [ -s $OUTP/$n.pt ]; then $PY fx_infer_hold.py $n=$OUTP/$n.pt >> $LOG 2>&1; st "NIGHT2_OK $n"; else st "NIGHT2_FAIL $n"; fi; }
( run PW5CT3_s96 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher /dev/shm/tch/train_tchCT3.npy --seed 96 ) &
sleep 40
( run PW5W5_s197 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher /dev/shm/tch/train_w5.npy --seed 197 ) &
sleep 40
( run PW5CT3N_s197 --addvalid '""' --vrep 0 --subset data/subset_all.npy --teacher /dev/shm/tch/train_tchCT3.npy --seed 197 ) &
wait
$PY fx_hj.py T_PW5CT3_s197 T_PW5CT3_s96 T_PW5W5_s197 T_PW5CT3N_s197 P2=T_PW5CT3_s197+T_PW5CT3_s96 > logs/fx_night2_hj.log 2>&1
st NIGHT2_DONE
