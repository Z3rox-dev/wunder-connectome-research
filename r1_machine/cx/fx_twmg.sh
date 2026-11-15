#!/bin/bash
# Lock-aware minGRU r0 twin continuation (pure distillation).  usage: fx_twmg.sh NAME INIT_LAST.pt TICK NB EPOCHS LR
cd /workspace/cx; PY=/venv/main/bin/python
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr|_vr2)?.py|train.py) --name" | wc -l; }
LOCK=/tmp/fx_slot.lock
waitslot() { while true; do exec 9>$LOCK; flock 9; if [ "$(ntr)" -lt 3 ]; then return; fi; flock -u 9; sleep 10; done; }
n=$1; base=$2; tick=$3; nb=$4; ep=$5; lr=$6
waitslot
( export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 WLOB_STALE2=0 CX_QTD=1 CX_FASTSCAN=1; unset CX_NOPIN
  $PY train.py --name $n --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1 --kd 1000 --epochs $ep --lr $lr --subset data/fit_r0.npy --evals 1 --seed 7 --teacher /workspace/tch_oof/ct4/train_tchCT4.npy --tick $tick --nb $nb --init $base > logs/$n.log 2>&1 ) 9>&- &
sleep 20; flock -u 9; wait
if grep -q "^DONE" logs/$n.log && [ -s runs/$n.pt ]; then ( export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 WLOB_STALE2=0 CX_QTD=1 CX_FASTSCAN=1; unset CX_NOPIN; $PY fx_infer_hold.py $n=runs/$n.pt >> $LOG 2>&1; $PY infer_valid.py $n=runs/$n.pt >> $LOG 2>&1 ); st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi
