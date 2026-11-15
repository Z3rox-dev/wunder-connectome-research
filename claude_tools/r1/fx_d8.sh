#!/bin/bash
# Day queue 8 (11-15): minGRU pair of r0, r0 fine-tune at kd 480 (twins; kd 120 gave the pair +19.6 on the next-period judge).  One job at a time, waits for a free slot.
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 WLOB_STALE2=0 CX_QTD=1 CX_FASTSCAN=1; unset CX_NOPIN
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr|_vr2)?.py|train.py) --name" | wc -l; }
waitslot() { sleep 3; while [ "$(ntr)" -ge 3 ]; do sleep 7; done; }
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
T4=/workspace/tch_oof/ct4/train_tchCT4.npy
ft() { n=$1; base=$2; tick=$3; nb=$4; ep=$5; kd=$6
  $PY train.py --name $n $C --kd $kd --epochs $ep --lr 0.0002 --subset data/fit_r0.npy --evals 1 --seed 7 --teacher $T4 --tick $tick --nb $nb --init $base > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs/$n.pt ]; then $PY fx_infer_hold.py $n=runs/$n.pt >> $LOG 2>&1; $PY infer_valid.py $n=runs/$n.pt >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
st D8_START
waitslot; ft SPMA15_r0_kd480 runs/MA15CT4N_s96_last.pt 3 15 4 480
waitslot; ft SPMA25_r0_kd480 runs/MA25CT4N_s197_last.pt 1 25 4 480
st D8_DONE
