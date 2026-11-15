"""r1: WorldLOB8-family checkpoint (agy, e.g. fe_ver 5 + GatedDelta) on the 400 held-out train pieces and on V2 -> pred_hold/T_NAME.npy, pred/NAME.npy"""
import sys, os, time, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
import common
from common import *
from agy_exp.models_v8 import WorldLOB8Net
from agy_exp.train_wlob8 import predict_wlob8
FASTSCAN[0] = True
n, p = sys.argv[1].split('=')
ck = torch.load(p, weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); arch = cfg.pop('arch', None); print('arch', arch, {k: cfg[k] for k in list(cfg)[:12]}, flush=True)
m = WorldLOB8Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd'], strict=True); m.eval()
TX, _ = load('train'); hold = np.sort(splits()['hold']); t = time.time()
P = predict_wlob8(m, TX, hold, bs=16, dev='cuda', chunk=2500, amp=True, mir=None); np.save('/workspace/pred_hold/T_' + n + '.npy', P.astype(np.float16)); print('hold done', f'{time.time() - t:.0f}s', flush=True)
VX, _ = load('valid'); v2 = np.sort(splits()['v2']); Q = np.zeros((1873, 20000, 2), np.float16); Q[v2] = predict_wlob8(m, VX, v2, bs=16, dev='cuda', chunk=2500, amp=True, mir=None).astype(np.float16)
np.save('/dev/shm/pred/' + n + '.npy', Q); print('INFER8_DONE', n, flush=True)
