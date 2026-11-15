#!/bin/bash
# Main box (user-approved): RECENCY-AWARE CROSS-FITTED TEACHER. Fold models VC_s96/VC_s197 = T12H on train + V2 x3 (KD teacher12); VA_s96/VA_s197 (train + V1 x3) already exist.
# valid targets: V1 rows <- mean(VC) (out-of-sample), V2 rows <- mean(VA) (out-of-sample), each blended 50/50 with teacher12. Train rows keep teacher12.
# Then BV3R students (train + valid x3, these targets) + gentle KD fine-tune on all valid (BV3F recipe) -> package. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name VC_s96 $A --addvalid v2 --vrep 3 --seed 96 > logs/VC_s96.log 2>&1 &
until grep -q REC1_DONE logs/queue_rec1.out 2>/dev/null; do sleep 60; done
python train.py --name VC_s197 $A --addvalid v2 --vrep 3 --seed 197 > logs/VC_s197.log 2>&1 &
wait
python eval_mix.py VC_s96 VC_s197 > logs/vc_eval.log 2>&1
python - <<'PY'
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); from common import *
sp = splits(); v1, v2 = sp['v1'], sp['v2']
T = np.load('/dev/shm/valid_tch12.npy').astype(np.float32)
fa = np.mean([np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in ('VA_s96', 'VA_s197')], 0)   # trained with V1 -> use on V2
fc = np.mean([np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in ('VC_s96', 'VC_s197')], 0)   # trained with V2 -> use on V1
R = T.copy(); R[v2] = 0.5 * T[v2] + 0.5 * fa[v2]; R[v1] = 0.5 * T[v1] + 0.5 * fc[v1]
np.save('/dev/shm/valid_tch12R.npy', R.astype(np.float16))
if not os.path.exists('/dev/shm/train_tch12R.npy'): os.symlink('/dev/shm/train_tch12.npy', '/dev/shm/train_tch12R.npy')
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
def sc(P, ids):
    ys, ps, ws = [], [], []
    for i in ids:
        m = np.asarray(VM[i], np.float32) * (np.arange(L) >= 99); k = m > 0; ys.append(np.asarray(VY[i], np.float32)[k]); ps.append(P[i][k]); ws.append(m[k])
    y, p, w = map(np.concatenate, (ys, ps, ws)); o = []
    for t in range(2):
        yy = np.clip(y[:, t], -2, 2); pp = np.clip(p[:, t], -2, 2); ww = np.abs(yy) * w; s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
print('teacher quality on its own (out-of-sample) rows: teacher12 V1 %.4f V2 %.4f | fold teachers V1(VC) %.4f V2(VA) %.4f | blended V1 %.4f V2 %.4f' % (sc(T, v1), sc(T, v2), sc(fc, v1), sc(fa, v2), sc(R, v1), sc(R, v2)))
PY
echo RTEACH_DONE
