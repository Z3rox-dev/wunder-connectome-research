"""r1: PyTorch predictions (training path, amp bf16) of a WorldLOB5 checkpoint on a subset of TRAIN sequences -> OUT_p.npy (n, 20000, 2) float16 and OUT_idx.npy.
usage: infer_w5_train.py OUT CKPT SUBSET.npy"""
import numpy as np, sys, os, time, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
import common
from common import load, FASTSCAN
from agy_exp.models_v5 import WorldLOB5Net
from agy_exp.train_wlob5 import predict_wlob5
out, ckp, sub = sys.argv[1], sys.argv[2], sys.argv[3]
FASTSCAN[0] = True; TX, _ = load('train'); idx = np.sort(np.load(sub)); t0 = time.time()
ck = torch.load(ckp, weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); cfg.pop('arch'); m = WorldLOB5Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd'], strict=True); m.eval()
P = predict_wlob5(m, TX, idx, bs=16, dev='cuda', chunk=2500, amp=True, mir=None).astype(np.float16)
np.save(out + '_p.npy', P); np.save(out + '_idx.npy', idx); print('INFER_TRAIN_DONE', out, P.shape, f'{time.time() - t0:.0f}s', flush=True)
