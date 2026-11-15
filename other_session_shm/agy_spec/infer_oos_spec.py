"""Infer WorldLOB5Net checkpoints on OOS splits (hold=400, v2=937) -> /dev/shm/pred_hold/T_<NAME>.npy and /dev/shm/pred_v2/<NAME>.npy.
Usage: infer_oos_spec.py [--w15 a,b,c,d] [--reg R] NAME=CKPT ...
"""
import os
import sys
import time
import argparse
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
from common import load, splits, FASTSCAN
from agy_exp.models_v5 import WorldLOB5Net
from agy_exp.train_wlob5 import predict_wlob5

FASTSCAN[0] = True
PH = '/dev/shm/pred_hold/'
PV = '/dev/shm/pred_v2/'
os.makedirs(PH, exist_ok=True)
os.makedirs(PV, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument('--w15', default='')
ap.add_argument('specs', nargs='+')
args = ap.parse_args()

w15_ovr = None
if args.w15:
    w15_ovr = [float(x) for x in args.w15.split(',')]
    assert len(w15_ovr) == 4

TX, _ = load('train')
VX, _ = load('valid')
sp = splits()
hold = np.sort(sp['hold'])
v2 = np.sort(sp['v2'])

for spec in args.specs:
    name, ckpt = spec.split('=', 1)
    p_h = PH + 'T_' + name + '.npy'
    p_v = PV + name + '.npy'
    if os.path.exists(p_h) and os.path.exists(p_v):
        print('skip', name, flush=True)
        continue
    t0 = time.time()
    ck = torch.load(ckpt, weights_only=False, map_location='cpu')
    cfg = dict(ck['cfg'])
    cfg.pop('arch', None)
    m = WorldLOB5Net(ck['dscale'], **cfg).cuda()
    m.load_state_dict(ck['sd'], strict=True)
    if w15_ovr is not None:
        m.w15.copy_(torch.tensor(w15_ovr, device='cuda', dtype=torch.float32))
    m.eval()
    print(f'{name}: w15={[round(float(v),3) for v in m.w15.tolist()]}', flush=True)
    if not os.path.exists(p_h):
        ph = predict_wlob5(m, TX, hold, bs=16, dev='cuda', chunk=2500, amp=True, mir=None)
        np.save(p_h, ph.astype(np.float16))
    if not os.path.exists(p_v):
        pv = predict_wlob5(m, VX, v2, bs=16, dev='cuda', chunk=2500, amp=True, mir=None)
        np.save(p_v, pv.astype(np.float16))
    print(f'{name}: done ({time.time() - t0:.1f}s)', flush=True)
