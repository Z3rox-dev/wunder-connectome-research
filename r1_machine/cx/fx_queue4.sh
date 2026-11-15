#!/bin/bash
# third slot next to the two honest students (HA, HB): F steps of agy's CT4 WL5 students, then the second r0 minGRU student of CT4 (+F), then the release line for fx_honF2.sh.
cd /workspace/cx; PY=/venv/main/bin/python
LOG=logs/fx_queue3.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5.py|train.py) --name" | wc -l; }
waitslot() { sleep 5; while [ "$(ntr)" -ge 3 ]; do sleep 20; done; }
st Q4_START
waitslot; ./fx_fct4.sh; st Q4_FCT4_DONE
waitslot
( export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 WLOB_STALE2=0 CX_QTD=1 CX_FASTSCAN=1; unset CX_NOPIN
  T=/workspace/tch_oof/ct4/train_tchCT4.npy; TF=/dev/shm/tch/train_tchCT3F.npy
  C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
  $PY train.py --name MA25CT4_s197 $C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2 --teacher $T --tick 1 --nb 25 --seed 197 > logs/MA25CT4_s197.log 2>&1
  if grep -q "^DONE" logs/MA25CT4_s197.log && [ -s runs/MA25CT4_s197_last.pt ]; then st "Q4_OK MA25CT4_s197"
    $PY train.py --name MA25CT4F_s197 $C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7 --teacher $TF --tick 1 --nb 25 --init runs/MA25CT4_s197_last.pt > logs/MA25CT4F_s197.log 2>&1
    grep -q "^DONE" logs/MA25CT4F_s197.log && [ -s runs/MA25CT4F_s197.pt ] && st "Q4_OK MA25CT4F_s197" || st "Q4_FAIL MA25CT4F_s197"
  else st "Q4_FAIL MA25CT4_s197"; fi )
st "Q3_FCT4_END"      # releases fx_honF2.sh (it checks the slot count itself)
st Q4_DONE
