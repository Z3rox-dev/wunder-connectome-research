"""r1: PyTorch predictions (training path, amp bf16) of a WorldLOB5 checkpoint on a list of TRAIN pieces (+ the 400 hold pieces), optional 2-view mirror on r1-r3.
usage: fx_infer_tr.py NAME CKPT IDX.npy[,IDX2.npy|none] MIRROR(0|1)  -> /workspace/tch_oof/NAME_idx.npy, NAME_p.npy (n, 20000, 2) float16, and /dev/shm/pred_hold/T_NAME.npy"""
import sys, os, time, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
import common
from common import *
FASTSCAN[0] = True
from agy_exp.models_v5 import WorldLOB5Net
from agy_exp.train_wlob5 import predict_wlob5
name, ckp, idxf, mirror = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
OUT = '/workspace/tch_oof/'; os.makedirs(OUT, exist_ok=True)
hold = np.sort(splits()['hold'])
idx = hold if idxf == 'none' else np.unique(np.concatenate([np.load(f) for f in idxf.split(',')] + [hold]))
TX, TY = load('train'); t = time.time()
ck = torch.load(ckp, weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); cfg.pop('arch')
m = WorldLOB5Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd'], strict=True); m.eval()
mir = None
if mirror:
    from mirror import MirrorT
    mir = MirrorT().cuda()
P = np.zeros((len(idx), 20000, 2), np.float16); B = 400
for i in range(0, len(idx), B):
    P[i:i + B] = predict_wlob5(m, TX, idx[i:i + B], bs=16, dev='cuda', chunk=2500, amp=True, mir=mir, mirreg=(1, 2, 3)).astype(np.float16)
    print(name, min(i + B, len(idx)), len(idx), f'{time.time() - t:.0f}s', flush=True)
np.save(OUT + name + '_idx.npy', idx); np.save(OUT + name + '_p.npy', P)
np.save('/dev/shm/pred_hold/T_' + name + '.npy', P[np.searchsorted(idx, hold)]); print('INFER_TR_DONE', name, flush=True)
