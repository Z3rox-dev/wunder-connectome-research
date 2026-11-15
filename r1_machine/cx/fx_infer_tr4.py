"""r1: as fx_infer_tr.py for a WorldLOB4 checkpoint (single view): predictions on a list of TRAIN pieces + the 400 hold pieces.
usage: fx_infer_tr4.py NAME CKPT IDX.npy  -> /workspace/tch_oof/NAME_idx.npy, NAME_p.npy, /dev/shm/pred_hold/T_NAME.npy"""
import sys, os, time, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
import common
from common import *
FASTSCAN[0] = True
from agy_exp.models_v4 import WorldLOB4Net
from agy_exp.train_wlob4 import predict_wlob4
name, ckp, idxf = sys.argv[1], sys.argv[2], sys.argv[3]
OUT = '/workspace/tch_oof/'; hold = np.sort(splits()['hold']); idx = np.unique(np.concatenate([np.load(idxf), hold]))
TX, TY = load('train'); t = time.time()
ck = torch.load(ckp, weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); cfg.pop('arch')
m = WorldLOB4Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval()
P = np.zeros((len(idx), 20000, 2), np.float16); B = 400
for i in range(0, len(idx), B):
    P[i:i + B] = predict_wlob4(m, TX, idx[i:i + B], bs=16, dev='cuda', chunk=2500, amp=True).astype(np.float16)
    print(name, min(i + B, len(idx)), len(idx), f'{time.time() - t:.0f}s', flush=True)
np.save(OUT + name + '_idx.npy', idx); np.save(OUT + name + '_p.npy', P)
np.save('/dev/shm/pred_hold/T_' + name + '.npy', P[np.searchsorted(idx, hold)]); print('INFER_TR_DONE', name, flush=True)
