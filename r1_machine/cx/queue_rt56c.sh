#!/bin/bash
# RT56c = RT56b with the C-set LRU students fine-tuned like RT52's B (F step: 3 ep on all valid, lr 2e-4) on cross-fitted valid targets
# that include LRU members: LTLR = (6 minGRU + 4 TCN + 4 LRU) valid predictions, V1 rows from train+V2 members, V2 rows from train+V1 members.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
fail() { echo "RT56C_FAIL $1" >> logs/queue_lab.out; exit 1; }
S3="ssh -o StrictHostKeyChecking=no -p 15893 root@183.88.235.132"
until grep -q "^DONE best" logs/LE8LRUV2_s96.log 2>/dev/null && $S3 'grep -q "^DONE best" /workspace/cx/logs/LE8LRUV2_s197.log' 2>/dev/null; do sleep 60; done
scp -q -o StrictHostKeyChecking=no -P 15893 root@183.88.235.132:/workspace/cx/runs/LE8LRUV2_s197.pt runs/ || fail fetch
python xfit_valid.py XL2 LE8LRUV2_s96 LE8LRUV2_s197 > logs/rt56c_xl2.log 2>&1 || fail xl2
python xfit_valid.py XL1 LE8LRU_s96 LE8LRU_s197 LE8LRU_s300 > logs/rt56c_xl1.log 2>&1 || fail xl1
python - > logs/ltlr_build.log 2>&1 <<'PY' || fail compose
import sys, numpy as np; sys.path.insert(0, '/workspace/cx'); from common import *
sp = splits(); v1, v2 = sp['v1'], sp['v2']; VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
g = lambda n: np.load(f'/dev/shm/xv_{n}.npy').astype(np.float32)
V = np.zeros((len(VY), L, 2), np.float32)
V[v1] = (6 * g('XV2M')[v1] + 4 * g('XT2')[v1] + 4 * g('XL2')[v1]) / 14; V[v2] = (6 * g('XV1M')[v2] + 4 * g('XT1')[v2] + 4 * g('XL1')[v2]) / 14
for k, ids in (('v1', v1), ('v2', v2)): print(f'{k} cross-fitted LTLR {score(np.asarray(VY[ids]), V[ids], np.asarray(VM[ids]))[0]:.4f}')
np.save('/dev/shm/valid_tchLTLR.npy', V.astype(np.float16)); print('DONE')
PY
ln -sf /dev/shm/train_tchLTAR.npy /dev/shm/train_tchLTLR.npy      # train part unused by --validonly
H="--validonly all --epochs 3 --lr 0.0002 --cell lru-N96 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 0 --graph 1 --sx 256,2048"
for s in 96 197; do python train.py --name QLRF_s$s $H --teacher /dev/shm/train_tchLTLR.npy --init runs/QLR_s${s}_last.pt --seed 7 > logs/QLRF_s$s.log 2>&1 || fail f$s; done
C1_PROBE=runs/c1_probe500.npz python make_csub9.py sub/RT56c --a runs/PARF_s96_last.pt runs/PARF_s197_last.pt --b runs/QBRF_s96_last.pt runs/QBRF_s197_last.pt runs/LX_s96F_last.pt --c runs/QLRF_s96_last.pt runs/QLRF_s197_last.pt > logs/rt56c_build.log 2>&1 || fail build
ref311/bin/python check_submission.py sub/RT56c 40 > logs/check_RT56c_40.log 2>&1 || fail check
cp sub/RT56c.zip /workspace/submission_RT56c_RT56b_LRUrecency.zip && echo RT56C_DONE >> logs/queue_lab.out
