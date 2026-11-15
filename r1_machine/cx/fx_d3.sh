#!/bin/bash
# Day queue 3 (11-15): the minGRU pair of r0 is trained with an effective teacher weight of 15 on r0 (kd 30 x kdreg 0.5).  Twins: r0 fine-tune (4 epochs, lr 2e-4, fit r0 sequences)
# with kd 120 (effective 60) and kd 240, against the default-kd fine-tune SPMA15_r0 / SPMA25_r0 and the generalist twins; judged on hold and on all valid (next period).  Then starts queue 2.
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 WLOB_STALE2=0 CX_QTD=1 CX_FASTSCAN=1; unset CX_NOPIN
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr)?.py|train.py) --name" | wc -l; }
waitslot() { sleep 5; while [ "$(ntr)" -ge 3 ]; do sleep 20; done; }
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
T4=/workspace/tch_oof/ct4/train_tchCT4.npy
ft() { n=$1; base=$2; tick=$3; nb=$4; ep=$5; kd=$6
  $PY train.py --name $n $C --kd $kd --epochs $ep --lr 0.0002 --subset data/fit_r0.npy --evals 1 --seed 7 --teacher $T4 --tick $tick --nb $nb --init $base > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs/$n.pt ]; then $PY fx_infer_hold.py $n=runs/$n.pt >> $LOG 2>&1; $PY infer_valid.py $n=runs/$n.pt >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
st D3_START
waitslot; ft SPMA15_r0_kd120 runs/MA15CT4N_s96_last.pt 3 15 4 120
waitslot; ft SPMA25_r0_kd120 runs/MA25CT4N_s197_last.pt 1 25 4 120
waitslot; ft SPMA15_r0_kd240 runs/MA15CT4N_s96_last.pt 3 15 4 240
waitslot; ft SPMA25_r0_kd240 runs/MA25CT4N_s197_last.pt 1 25 4 240
st D3_DONE
cd /workspace/cx && ./fx_d2.sh > logs/fx_d2.out 2>&1
