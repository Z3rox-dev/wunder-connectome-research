"""r1: PyTorch predictions of a WorldLOB5 checkpoint on the V2 sequences (other sequences left at 0), training path (amp bf16) or fp32.
usage: infer_w5.py OUTNAME CKPT amp|fp32     -> /dev/shm/pred/OUTNAME.npy"""
import numpy as np, sys, os, time, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
import common
from common import load, splits, FASTSCAN
from agy_exp.models_v5 import WorldLOB5Net
from agy_exp.train_wlob5 import predict_wlob5
out, ckp, mode = sys.argv[1], sys.argv[2], sys.argv[3]
FASTSCAN[0] = True; VX, _ = load('valid'); v2 = np.sort(splits()['v2']); t0 = time.time()
ck = torch.load(ckp, weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); cfg.pop('arch'); m = WorldLOB5Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd'], strict=True); m.eval()
P = np.zeros((1873, 20000, 2), np.float16); P[v2] = predict_wlob5(m, VX, v2, bs=16, dev='cuda', chunk=2500, amp=(mode == 'amp'), mir=None, mirreg=(1, 2, 3)).astype(np.float16)
np.save('/dev/shm/pred/' + out + '.npy', P); print('INFER_DONE', out, mode, f'{time.time() - t0:.0f}s', flush=True)
