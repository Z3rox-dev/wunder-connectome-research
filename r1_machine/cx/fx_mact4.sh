#!/bin/bash
# r0 minGRU pair distilled from agy's CT4 teacher (recipes of MA15CT3 / MA25CT3 in ct3rest.sh; only the teacher differs), then the F step with the cross-fitted CT3F valid teacher.
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 WLOB_STALE2=0 CX_QTD=1 CX_FASTSCAN=1; unset CX_NOPIN
LOG=logs/fx_mact4.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
T=/workspace/tch_oof/ct4/train_tchCT4.npy; TF=/dev/shm/tch/train_tchCT3F.npy
[ -s $T ] && [ -s /workspace/tch_oof/ct4/valid_tchCT4.npy ] && [ -e $TF ] || { st "MACT4_FAIL teacher files"; exit 1; }
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
one() { n=$1; tick=$2; nb=$3; seed=$4
  $PY train.py --name ${n}_s$seed $C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2 --teacher $T --tick $tick --nb $nb --seed $seed > logs/${n}_s$seed.log 2>&1
  grep -q "^DONE" logs/${n}_s$seed.log && [ -s runs/${n}_s${seed}_last.pt ] || { st "MACT4_FAIL ${n}_s$seed"; return 1; }
  st "MACT4_OK ${n}_s$seed"
  $PY train.py --name ${n}F_s$seed $C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7 --teacher $TF --tick $tick --nb $nb --init runs/${n}_s${seed}_last.pt > logs/${n}F_s$seed.log 2>&1
  grep -q "^DONE" logs/${n}F_s$seed.log && [ -s runs/${n}F_s$seed.pt ] && st "MACT4_OK ${n}F_s$seed" || st "MACT4_FAIL ${n}F_s$seed"; }
st MACT4_START
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5.py|train.py) --name" | wc -l; }
( one MA15CT4 3 15 96 ) &
sleep 120
while [ "$(ntr)" -ge 3 ]; do sleep 20; done
( one MA25CT4 1 25 197 ) &
wait
st MACT4_DONE
