#!/bin/bash
# FULLY CLEAN "period P -> period P+1" check of the more-teacher lever on r3 (11-15):
#   teacher OQ2r on the fit r3 sequences = 0.5 TQU (in-period teacher: its members saw train + V1, never V2) + 0.5 cross-fitted labels-only WL5 members trained on ONE HALF of fit and
#   predicting the other half (L5RA / L5RB RG, L5GA / L5GB GLA: they never saw any valid sequence);  base student STW5OQ2_s96 (fit only, same teacher family).
#   specialists on fit r3: kd 30 (4 ep), kd 1000 (4 ep), kd 1000 (8 ep).  CLEAN judge = V2 only (TQU knows V1).
cd /workspace/cx; PY=/venv/main/bin/python; mkdir -p /dev/shm/cln
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
$PY - >> logs/fx_cln2.log 2>&1 <<'PY'
import numpy as np
a = np.load('/workspace/cx/data/fold_a.npy'); b = np.load('/workspace/cx/data/fold_b.npy'); f3 = np.load('/workspace/cx/data/fit_r3.npy')
np.save('/dev/shm/cln/fold_a_r3.npy', np.intersect1d(a, f3)); np.save('/dev/shm/cln/fold_b_r3.npy', np.intersect1d(b, f3)); print('r3 halves', len(np.intersect1d(a, f3)), len(np.intersect1d(b, f3)))
PY
$PY infer_w5_train.py /dev/shm/cln/OA_R runs_x/L5RA_s300.pt /dev/shm/cln/fold_b_r3.npy >> logs/fx_cln2.log 2>&1
$PY infer_w5_train.py /dev/shm/cln/OB_R runs_x/L5RB_s300.pt /dev/shm/cln/fold_a_r3.npy >> logs/fx_cln2.log 2>&1
$PY infer_w5_train.py /dev/shm/cln/OA_G runs_x/L5GA_s300.pt /dev/shm/cln/fold_b_r3.npy >> logs/fx_cln2.log 2>&1
$PY infer_w5_train.py /dev/shm/cln/OB_G runs_x/L5GB_s300.pt /dev/shm/cln/fold_a_r3.npy >> logs/fx_cln2.log 2>&1
$PY - >> logs/fx_cln2.log 2>&1 <<'PY'
import numpy as np
TQ = np.load('/dev/shm/tch/train_tchTQU.npy', mmap_mode='r'); N = TQ.shape[0]
out = np.lib.format.open_memmap('/dev/shm/cln/train_tchOQ2r.npy', mode='w+', dtype=np.float16, shape=(N, 20000, 2))
for j in range(0, N, 400): out[j:j + 400] = TQ[j:j + 400]
n = 0
for h in ('A', 'B'):
    r = np.load(f'/dev/shm/cln/O{h}_R_p.npy', mmap_mode='r'); g = np.load(f'/dev/shm/cln/O{h}_G_p.npy', mmap_mode='r'); idx = np.load(f'/dev/shm/cln/O{h}_R_idx.npy'); assert (idx == np.load(f'/dev/shm/cln/O{h}_G_idx.npy')).all()
    for j in range(0, len(idx), 256):
        ii = idx[j:j + 256]; out[ii] = (0.5 * np.asarray(TQ[ii], np.float32) + 0.25 * np.asarray(r[j:j + 256], np.float32) + 0.25 * np.asarray(g[j:j + 256], np.float32)).astype(np.float16)
    n += len(idx)
out.flush(); print('OQ2r teacher written on', n, 'fit r3 sequences (cross-fitted members + TQU)')
PY
ln -sfn /dev/shm/tch/valid_tchTQU.npy /dev/shm/cln/valid_tchOQ2r.npy
grep -q "OQ2r teacher written" logs/fx_cln2.log || { st "CLN2_FAIL teacher"; exit 1; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr|_vr2)?.py|train.py) --name" | wc -l; }
LOCK=/tmp/fx_slot.lock
waitslot() { while true; do exec 9>$LOCK; flock 9; if [ "$(ntr)" -lt 3 ]; then return; fi; flock -u 9; sleep 10; done; }
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
tw() { n=$1; kd=$2; ep=$3
  waitslot
  ( $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell rglru-H192-k4-c1536-g80 $WT --mirror "" --kd $kd --odrop 0.03 --ema 0.98 --epochs $ep --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r3.npy --teacher /dev/shm/cln/train_tchOQ2r.npy --init runs_x/STW5OQ2_s96.pt --seed 96 --evals 1 > logs/$n.log 2>&1 ) 9>&- &
  sleep 20; flock -u 9; wait
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
st CLN2_START
[ -s /dev/shm/pred/STW5OQ2_s96.npy ] || { $PY infer_w5.py STW5OQ2_s96 runs_x/STW5OQ2_s96.pt amp >> $LOG 2>&1; }
( tw OQS_kd30 30 4.0 ) &
sleep 45
( tw OQS_kd1000 1000 4.0 ) &
sleep 45
( tw OQS_kd1000e8 1000 8.0 ) &
wait
st CLN2_DONE
