#!/bin/bash
# RT52 = recency cross-fit on BOTH sides: B teacher LTAR = LTA train part + cross-fitted valid (V1 rows from 6 LE8V2 + 4 LE8TCNV2 (train + V2 x3),
# V2 rows from 6 LE8F + 4 LE8TCN (train + V1 x3)); QB_s96/s197 fine-tuned on all valid with LTAR (QBRF) -> RT52 = A PARF x2 / B QBRF x2 + LX_s96F.
# Then (for RT53) QBR_s96/s197 trained from scratch with LTAR + F (QBRRF); RT53 = A PARRF x2 / B QBRRF x2 + LX_s96F (needs PARR_DONE).
# Markers RT52_DONE/RT52_FAIL, RT53_DONE/RT53_FAIL. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S3="ssh -o StrictHostKeyChecking=no -p 15893 root@183.88.235.132"
until grep -qxE 'TCNV2M_(DONE|FAIL)' logs/queue_lab.out; do sleep 60; done
grep -qx TCNV2M_FAIL logs/queue_lab.out && { echo RT52_FAIL >> logs/queue_lab.out; exit 1; }
until $S3 'cd /workspace/cx; grep -q "^DONE best" logs/LE8TCNV2_s96.log && grep -q "^DONE best" logs/LE8TCNV2_s197.log' 2>/dev/null; do sleep 120; done
for s in 96 197; do scp -o StrictHostKeyChecking=no -P 15893 root@183.88.235.132:/workspace/cx/runs/LE8TCNV2_s$s.pt runs/ 2>/dev/null; done
for s in 96 197 300 400; do [ -s runs/LE8TCNV2_s$s.pt ] || { echo RT52_FAIL >> logs/queue_lab.out; exit 1; }; done
python xfit_valid.py XT1 LE8TCN_s96 LE8TCN_s197 LE8TCN_s300 LE8TCN_s400 > logs/rt52_xt1.log 2>&1 && python xfit_valid.py XT2 LE8TCNV2_s96 LE8TCNV2_s197 LE8TCNV2_s300 LE8TCNV2_s400 > logs/rt52_xt2.log 2>&1 || { echo RT52_FAIL >> logs/queue_lab.out; exit 1; }
python - > logs/ltar_build.log 2>&1 <<'PY' || { echo RT52_FAIL >> logs/queue_lab.out; exit 1; }
import sys, numpy as np; sys.path.insert(0, '/workspace/cx'); from common import *
sp = splits(); v1, v2 = sp['v1'], sp['v2']; VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
g = lambda n: np.load(f'/dev/shm/xv_{n}.npy').astype(np.float32)
A = np.array(np.load('/dev/shm/valid_tchLTA.npy')); V = A.copy()
V[v1] = ((6 * g('XV2M')[v1] + 4 * g('XT2')[v1]) / 10).astype(np.float16); V[v2] = ((6 * g('XV1M')[v2] + 4 * g('XT1')[v2]) / 10).astype(np.float16)
for k, ids in (('v1', v1), ('v2', v2)):
    y = np.asarray(VY[ids]); m = np.asarray(VM[ids]); print(f'{k} cross-fitted {score(y, V[ids].astype(np.float32), m)[0]:.4f} | LTA in-sample {score(y, A[ids].astype(np.float32), m)[0]:.4f}')
np.save('/dev/shm/valid_tchLTAR.npy', V); print('DONE')
PY
ln -sf /dev/shm/train_tchLTA.npy /dev/shm/train_tchLTAR.npy
H="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1 --sx 256,2048"
for s in 96 197; do python train.py --name QBRF_s$s $H --teacher /dev/shm/train_tchLTAR.npy --init runs/QB_s${s}_last.pt --seed 7 > logs/QBRF_s$s.log 2>&1; done
[ -s runs/QBRF_s96_last.pt ] && [ -s runs/QBRF_s197_last.pt ] || { echo RT52_FAIL >> logs/queue_lab.out; exit 1; }
python make_csub6.py sub/RT52 --a runs/PARF_s96_last.pt runs/PARF_s197_last.pt --b runs/QBRF_s96_last.pt runs/QBRF_s197_last.pt runs/LX_s96F_last.pt > logs/rt52_build.log 2>&1 && ref311/bin/python check_submission.py sub/RT52 40 > logs/check_RT52_40.log 2>&1 && \
cp sub/RT52.zip /workspace/submission_RT52_recencyXfit_bothsides.zip && echo RT52_DONE >> logs/queue_lab.out || echo RT52_FAIL >> logs/queue_lab.out
# ---- RT53: B students from scratch with the honest teacher ----
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchLTAR.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
for s in 96 197; do
  python train.py --name QBR_s$s $B --seed $s > logs/QBR_s$s.log 2>&1 && \
  python train.py --name QBRRF_s$s $H --teacher /dev/shm/train_tchLTAR.npy --init runs/QBR_s${s}_last.pt --seed 7 > logs/QBRRF_s$s.log 2>&1
done
until grep -qxE 'PARR_(DONE|FAIL)' logs/queue_lab.out; do sleep 60; done
[ -s runs/QBRRF_s96_last.pt ] && [ -s runs/QBRRF_s197_last.pt ] && [ -s runs/PARRF_s96_last.pt ] && [ -s runs/PARRF_s197_last.pt ] || { echo RT53_FAIL >> logs/queue_lab.out; exit 1; }
python make_csub6.py sub/RT53 --a runs/PARRF_s96_last.pt runs/PARRF_s197_last.pt --b runs/QBRRF_s96_last.pt runs/QBRRF_s197_last.pt runs/LX_s96F_last.pt > logs/rt53_build.log 2>&1 && ref311/bin/python check_submission.py sub/RT53 40 > logs/check_RT53_40.log 2>&1 && \
cp sub/RT53.zip /workspace/submission_RT53_honestteacher_fromscratch.zip && echo RT53_DONE >> logs/queue_lab.out || echo RT53_FAIL >> logs/queue_lab.out
