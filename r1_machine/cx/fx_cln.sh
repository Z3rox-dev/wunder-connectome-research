#!/bin/bash
# Clean-teacher check of the "more teacher" lever on r3 (11-15): teacher = mean of two labels-only WL5 nets trained on FIT ONLY (never saw valid or hold), predicted in sample on the fit r3
# sequences (same kind of members as the production teacher CT6 on r3, minus the knowledge of the valid period).  Twins from STW5C6N_s96: strong specialist at kd 30, kd 1000, kd 1000 x 8 epochs.
cd /workspace/cx; PY=/venv/main/bin/python; mkdir -p /dev/shm/cln
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
$PY infer_w5_train.py /dev/shm/cln/L5R audit_wl5/WLOB5ST_s300.pt data/fit_r3.npy >> logs/fx_cln.log 2>&1
$PY infer_w5_train.py /dev/shm/cln/L5G audit_wl5/WLOB5GST_s300.pt data/fit_r3.npy >> logs/fx_cln.log 2>&1
$PY - >> logs/fx_cln.log 2>&1 <<'PY'
import numpy as np
a = np.load('/dev/shm/cln/L5R_p.npy', mmap_mode='r'); b = np.load('/dev/shm/cln/L5G_p.npy', mmap_mode='r'); idx = np.load('/dev/shm/cln/L5R_idx.npy'); assert (idx == np.load('/dev/shm/cln/L5G_idx.npy')).all()
out = np.lib.format.open_memmap('/dev/shm/cln/train_tchCLN.npy', mode='w+', dtype=np.float16, shape=(10607, 20000, 2)); out[:] = 0
for j in range(0, len(idx), 256): out[idx[j:j + 256]] = (0.5 * (np.asarray(a[j:j + 256], np.float32) + np.asarray(b[j:j + 256], np.float32))).astype(np.float16)
out.flush(); print('CLN teacher written', len(idx), 'sequences; rms', float(np.sqrt((np.asarray(out[idx[:50]], np.float32) ** 2).mean())))
PY
ln -sfn /dev/shm/tch/valid_tchTQU.npy /dev/shm/cln/valid_tchCLN.npy
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr|_vr2)?.py|train.py) --name" | wc -l; }
LOCK=/tmp/fx_slot.lock
waitslot() { while true; do exec 9>$LOCK; flock 9; if [ "$(ntr)" -lt 3 ]; then return; fi; flock -u 9; sleep 10; done; }
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
tw() { n=$1; kd=$2; ep=$3
  waitslot
  ( $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell rglru-H192-k4-c1536-g80 $WT --mirror "" --kd $kd --odrop 0.03 --ema 0.98 --epochs $ep --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r3.npy --teacher /dev/shm/cln/train_tchCLN.npy --init runs_x/STW5C6N_s96.pt --seed 96 --evals 1 > logs/$n.log 2>&1 ) 9>&- &
  sleep 20; flock -u 9; wait
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; $PY infer_w5_v1.py $n runs_x/$n.pt >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
st CLN_START
( tw CLN_kd30 30 4.0 ) &
sleep 45
( tw CLN_kd1000 1000 4.0 ) &
sleep 45
( tw CLN_kd1000e8 1000 8.0 ) &
wait
st CLN_DONE
