#!/bin/bash
# Main box: STRONG recency-aware teacher (5 fold-V1 + 6 fold-V2 models), blend weight chosen on out-of-sample halves, then BV3R2 students (train + valid x3, kd30; s96/s197 main, s400 support) + KD fine-tune -> package (300-seq check). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q VC2_DONE logs/queue_vc2.out 2>/dev/null; do sleep 120; done
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q VC3_DONE /workspace/cx/logs/queue_vc3.out' 2>/dev/null; do sleep 120; done
for n in VC_s300 VC_s400; do scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/$n.pt runs/; done
python eval_mix.py VCk60_s300 VCk60_s400 VC_s300 VC_s400 > logs/vc23_eval.log 2>&1
python - <<'PY' > logs/rteach2.log 2>&1
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); from common import *
sp = splits(); v1, v2 = sp['v1'], sp['v2']
T = np.load('/dev/shm/valid_tch12.npy').astype(np.float32)
F1 = ('VA_s96', 'VA_s197', 'VAk60_s96', 'VAk60_s197', 'VAk60_s300'); F2 = ('VC_s96', 'VC_s197', 'VCk60_s300', 'VCk60_s400', 'VC_s300', 'VC_s400')
fa = np.mean([np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in F1], 0)   # trained with V1 -> targets on V2
fc = np.mean([np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in F2], 0)   # trained with V2 -> targets on V1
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
best = None
for a in (0.0, 0.3, 0.5, 0.7, 1.0):
    R = T.copy(); R[v2] = (1 - a) * T[v2] + a * fa[v2]; R[v1] = (1 - a) * T[v1] + a * fc[v1]
    s = 0.5 * (sc(R, v1) + sc(R, v2)); print(f'fold weight {a}: V1 {sc(R, v1):.4f} V2 {sc(R, v2):.4f} mean {s:.4f}', flush=True)
    if best is None or s > best[0]: best = (s, a, R)
print('chosen fold weight', best[1])
np.save('/dev/shm/valid_tch12R2.npy', best[2].astype(np.float16))
if not os.path.exists('/dev/shm/train_tch12R2.npy'): os.symlink('/dev/shm/train_tch12.npy', '/dev/shm/train_tch12R2.npy')
PY
scp -q -P 44011 /dev/shm/valid_tch12R2.npy root@96.241.192.5:/workspace/cx/data/valid_tch12R2.npy
ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'cd /workspace/cx/data; ln -sf train_tch12.npy train_tch12R2.npy; cd ..; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; nohup python train.py --name BV3R2_T12H_s400 --addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12R2.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 400 > logs/BV3R2_T12H_s400.log 2>&1 && echo BV3R2S_DONE > logs/queue_bv3r2s.out &' 2>/dev/null
H="--addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name BV3R2_T12H_s96 $H --seed 96 > logs/BV3R2_T12H_s96.log 2>&1 &
sleep 120; python train.py --name BV3R2_T12H_s197 $H --seed 197 > logs/BV3R2_T12H_s197.log 2>&1 &
wait
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q BV3R2S_DONE /workspace/cx/logs/queue_bv3r2s.out' 2>/dev/null; do sleep 120; done
scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/BV3R2_T12H_s400_last.pt runs/
F="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128"
for s in 96 197 400; do python train.py --name BV3R2F_T12H_s$s $F --init runs/BV3R2_T12H_s${s}_last.pt --seed $s > logs/BV3R2F_T12H_s$s.log 2>&1; done
python make_csub5.py sub/BV3R2F_t12h3 sub/U19_t10x3 runs/BV3R2F_T12H_s96_last.pt runs/BV3R2F_T12H_s197_last.pt runs/BV3R2F_T12H_s400_last.pt > logs/bv3r2f_build.log 2>&1
ref311/bin/python check_submission.py sub/BV3R2F_t12h3 300 > logs/check_BV3R2F_300.log 2>&1
cp sub/BV3R2F_t12h3.zip /workspace/submission_BV3R2F_ckernel_hier_t12x3_strongrecencyteacher.zip; echo BV3R2F_DONE
