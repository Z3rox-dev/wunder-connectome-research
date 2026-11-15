#!/bin/bash
# CT7 (CT4 with the labels-only share on r0 fresh rows raised from .55/.55/.45 to .85/.85/.70): fit-only minGRU twins (judge against MA15CT4N / MA25CT4N),
# then the production r0 pair MA15CT7 / MA25CT7 (+ F step with the cross-fitted CT3F).  Never more than 3 trainings.
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 WLOB_STALE2=0 CX_QTD=1 CX_FASTSCAN=1; unset CX_NOPIN
LOG=logs/fx_ct7.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5.py|train.py) --name" | wc -l; }
waitslot() { sleep 5; while [ "$(ntr)" -ge 3 ]; do sleep 20; done; }
T=/workspace/tch_oof/ct7/train_tchCT7.npy; TF=/dev/shm/tch/train_tchCT3F.npy
[ -s $T ] || $PY fx_mkct7.py 0.85 0.85 0.70 >> $LOG 2>&1
grep -q "CT7_READY" $LOG && [ -s $T ] && [ -s /workspace/tch_oof/ct7/valid_tchCT7.npy ] || { st "CT7_FAIL teacher"; exit 1; }
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
twin() { n=$1; tick=$2; nb=$3; seed=$4
  $PY train.py --name ${n}_s$seed $C --epochs 14 --lr 0.001 --evals 2 --teacher $T --tick $tick --nb $nb --seed $seed > logs/${n}_s$seed.log 2>&1
  if grep -q "^DONE" logs/${n}_s$seed.log; then $PY fx_infer_hold.py ${n}_s$seed=runs/${n}_s$seed.pt >> $LOG 2>&1; $PY infer_valid.py ${n}_s$seed=runs/${n}_s$seed.pt >> $LOG 2>&1; st "CT7_OK ${n}_s$seed"; else st "CT7_FAIL ${n}_s$seed"; fi; }
prod() { n=$1; tick=$2; nb=$3; seed=$4
  $PY train.py --name ${n}_s$seed $C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2 --teacher $T --tick $tick --nb $nb --seed $seed > logs/${n}_s$seed.log 2>&1
  grep -q "^DONE" logs/${n}_s$seed.log && [ -s runs/${n}_s${seed}_last.pt ] || { st "CT7_FAIL ${n}_s$seed"; return 1; }
  st "CT7_OK ${n}_s$seed"
  $PY train.py --name ${n}F_s$seed $C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7 --teacher $TF --tick $tick --nb $nb --init runs/${n}_s${seed}_last.pt > logs/${n}F_s$seed.log 2>&1
  grep -q "^DONE" logs/${n}F_s$seed.log && [ -s runs/${n}F_s$seed.pt ] && st "CT7_OK ${n}F_s$seed" || st "CT7_FAIL ${n}F_s$seed"; }
st CT7_START
waitslot; ( twin MA15C7N 3 15 96 ) & sleep 90
waitslot; ( twin MA25C7N 1 25 197 ) & sleep 90
waitslot; ( prod MA15CT7 3 15 96 ) & sleep 90
waitslot; ( prod MA25CT7 1 25 197 ) &
wait
st CT7_DONE
