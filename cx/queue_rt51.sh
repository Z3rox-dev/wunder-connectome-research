#!/bin/bash
# RT51 = RT50 with the A students fine-tuned on a RECENCY-AWARE CROSS-FITTED teacher (site-proven R step 10-19/20, +.0002..+.0003):
# valid targets for V1 come from members trained on train + V2 x3 (LE8V2 x6, new), for V2 from members trained on train + V1 x3 (LE8F x6);
# train part = E8A. Then PA_s96/s197 fine-tuned 3 ep on all valid with this teacher (PARF). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
until grep -qx RT50_DONE logs/queue_lab.out || grep -qx RT50_FAIL logs/queue_lab.out; do sleep 30; done
for p in "96 197" "300 400" "500 600"; do set -- $p
  ./queue_lab.sh LE8V2 0 "--epochs 8 --addvalid v2 --vrep 3 --graph 1 --teacher data/train_tch10.npy" $1 &
  sleep 45
  ./queue_lab.sh LE8V2 0 "--epochs 8 --addvalid v2 --vrep 3 --graph 1 --teacher data/train_tch10.npy" $2 &
  wait
done
python xfit_valid.py XV2M LE8V2_s96 LE8V2_s197 LE8V2_s300 LE8V2_s400 LE8V2_s500 LE8V2_s600 > logs/xfit_v2m.log 2>&1
python xfit_valid.py XV1M LE8F_s96 LE8F_s197 LE8F_s300 LE8F_s400 LE8F_s500 LE8F_s600 > logs/xfit_v1m.log 2>&1
python - <<'PY' > logs/e8ar_build.log 2>&1
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
sp = splits(); a = np.load('/dev/shm/xv_XV1M.npy'); b = np.load('/dev/shm/xv_XV2M.npy'); out = a.copy(); out[sp['v1']] = b[sp['v1']]
np.save('/dev/shm/valid_tchE8AR.npy', out)
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32)
ins = np.load('/dev/shm/valid_tchE8A.npy', mmap_mode='r')
for k in ('v1', 'v2'):
    idx = sp[k]; y = np.asarray(VY[idx]); m = VM[idx]
    print(k, 'cross-fitted', round(score(y, out[idx].astype(np.float32), m)[0], 4), '| E8A in-sample', round(score(y, np.asarray(ins[idx], np.float32), m)[0], 4))
print('DONE')
PY
grep -q DONE logs/e8ar_build.log || { echo RT51_FAIL >> logs/queue_lab.out; exit 1; }
ln -sf /dev/shm/train_tchE8A.npy /dev/shm/train_tchE8AR.npy
H="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1"
for s in 96 197; do python train.py --name PARF_s$s $H --teacher /dev/shm/train_tchE8AR.npy --init runs/PA_s${s}_last.pt --seed 7 > logs/PARF_s$s.log 2>&1; done
[ -s runs/PARF_s96_last.pt ] && [ -s runs/PARF_s197_last.pt ] || { echo RT51_FAIL >> logs/queue_lab.out; exit 1; }
python make_csub6.py sub/RT51 --a runs/PARF_s96_last.pt runs/PARF_s197_last.pt --b runs/QB_s96F_last.pt runs/QB_s197F_last.pt runs/LX_s96F_last.pt > logs/rt51_build.log 2>&1 || { echo RT51_FAIL >> logs/queue_lab.out; exit 1; }
ref311/bin/python check_submission.py sub/RT51 40 > logs/check_RT51_40.log 2>&1
cp sub/RT51.zip /workspace/submission_RT51_recencyXfit_A_validFT.zip && echo RT51_DONE >> logs/queue_lab.out || echo RT51_FAIL >> logs/queue_lab.out
