#!/bin/bash
# VALID-USE BAGGING (in-period judge, A-side students of teacher E8): students on train + HALF of V1 (v1a / v1b) averaged as a pair vs the standard pair STE8 (v1 x3). x3 and x6 on the half.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
for VR in 3 6; do
  SK="--vrep $VR --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchE8.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --graph 1"
  python train.py --name VB${VR}a_s96 --addvalid v1a $SK --seed 96 > logs/VB${VR}a_s96.log 2>&1 & sleep 60
  python train.py --name VB${VR}b_s197 --addvalid v1b $SK --seed 197 > logs/VB${VR}b_s197.log 2>&1 & wait
done
python eval_mix.py VB3a_s96 VB3b_s197 VB6a_s96 VB6b_s197 STE8_s96 STE8_s197 > /dev/null 2>&1
python - > logs/vbag.log 2>&1 <<'PY'
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
sys.argv = sys.argv[:1]
exec(open('/workspace/cx/plots/v2abs.py').read().split('G = [v2]')[0])
G = [v2] + [v2[reg[v2] == g] for g in range(4)]; ld = lambda n: np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32)
for name, ns in [('standard pair (v1 x3, 2 seeds)', ['STE8_s96', 'STE8_s197']), ('bag x3: v1a + v1b', ['VB3a_s96', 'VB3b_s197']), ('bag x6: v1a + v1b', ['VB6a_s96', 'VB6b_s197']), ('single v1a x3', ['VB3a_s96']), ('single STE8_s96', ['STE8_s96'])]:
    P = sum(ld(n) for n in ns) / len(ns); q = [wp(g, P) for g in G]; print(f'{name:32s} V2 {q[0]:.4f} | r0 {q[1]:.4f} r1 {q[2]:.4f} r2 {q[3]:.4f} r3 {q[4]:.4f}')
PY
echo VBAG_DONE >> logs/queue_lab.out
