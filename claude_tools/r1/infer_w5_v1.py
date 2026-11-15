"""r1: add the V1 predictions of a WorldLOB5 checkpoint to an existing /dev/shm/pred/NAME.npy (which holds V2 only; V1 rows are zero).  Only meaningful for FIT-ONLY nets (twins):
for them every valid sequence is unseen, so V1 + V2 together are the 'next period' judge.   usage: infer_w5_v1.py NAME CKPT"""
import numpy as np, sys, os, time, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
import common
from common import load, splits, FASTSCAN
from agy_exp.models_v5 import WorldLOB5Net
from agy_exp.train_wlob5 import predict_wlob5
out, ckp = sys.argv[1], sys.argv[2]; f = '/dev/shm/pred/' + out + '.npy'
P = np.load(f); v1 = np.sort(splits()['v1'])
if float(np.abs(P[v1[:20]].astype(np.float32)).sum()) > 0: print('V1_ALREADY', out); sys.exit(0)
FASTSCAN[0] = True; VX, _ = load('valid'); t0 = time.time()
ck = torch.load(ckp, weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); cfg.pop('arch'); m = WorldLOB5Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd'], strict=True); m.eval()
P[v1] = predict_wlob5(m, VX, v1, bs=16, dev='cuda', chunk=2500, amp=True, mir=None, mirreg=(1, 2, 3)).astype(np.float16)
np.save(f, P); print('INFER_V1_DONE', out, f'{time.time() - t0:.0f}s', flush=True)
