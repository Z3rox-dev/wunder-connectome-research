"""r1: why does the C kernel differ from the PyTorch path on small ticks?  WorldLOB5 honest student on V2 with
  x32  : float32 inputs straight from the parquet (what the site feeds), chunk 2500, bf16
  c20k : float16-rounded inputs (training storage), ONE chunk of 20000 rows (pure streaming), bf16
usage: infer_w5b.py OUTBASE CKPT x32|c20k [name of a MODEL module variant]   -> /dev/shm/pred/OUTBASE_<mode>.npy"""
import numpy as np, sys, os, time, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
import common
from common import load, splits, FASTSCAN
from agy_exp.models_v5 import WorldLOB5Net
from agy_exp.train_wlob5 import predict_wlob5
out, ckp, mode = sys.argv[1], sys.argv[2], sys.argv[3]
FASTSCAN[0] = True; VX, _ = load('valid'); N = len(VX); L = 20000; v2 = np.sort(splits()['v2']); t0 = time.time()
ck = torch.load(ckp, weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); cfg.pop('arch'); m = WorldLOB5Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd'], strict=True); m.eval()
if mode == 'x32':
    X32 = np.load('/dev/shm/v2x32.npy', mmap_mode='r')
    class Sub:
        def __init__(s): s.shape = (N, L, 112); s.pos = {int(g): k for k, g in enumerate(v2)}
        def __len__(s): return N
        def __getitem__(s, idx): return np.stack([np.asarray(X32[s.pos[int(i)]]) for i in np.atleast_1d(idx)])
    p = predict_wlob5(m, Sub(), v2, bs=16, dev='cuda', chunk=2500, amp=True)
elif mode == 'c20k': p = predict_wlob5(m, VX, v2, bs=6, dev='cuda', chunk=20000, amp=True)
elif mode == 'x32c20k':
    X32 = np.load('/dev/shm/v2x32.npy', mmap_mode='r')
    class Sub:
        def __init__(s): s.shape = (N, L, 112); s.pos = {int(g): k for k, g in enumerate(v2)}
        def __len__(s): return N
        def __getitem__(s, idx): return np.stack([np.asarray(X32[s.pos[int(i)]]) for i in np.atleast_1d(idx)])
    p = predict_wlob5(m, Sub(), v2, bs=6, dev='cuda', chunk=20000, amp=True)
P = np.zeros((N, L, 2), np.float16); P[v2] = p.astype(np.float16)
np.save(f'/dev/shm/pred/{out}_{mode}.npy', P); print('INFER_DONE', out, mode, f'{time.time() - t0:.0f}s', flush=True)
