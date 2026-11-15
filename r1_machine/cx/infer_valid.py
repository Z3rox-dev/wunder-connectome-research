"""r1: predictions of checkpoints on ALL valid sequences -> /dev/shm/pred/NAME.npy (float16, (1873, 20000, 2)).
usage: python infer_valid.py NAME=path [NAME=path ...]   (skips names already done)"""
import sys, os, time, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
import common
from common import *
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.train_wlob2 import predict_wlob2
from agy_exp.models_v3 import WorldLOB3Net
from agy_exp.train_wlob3 import predict_wlob3
FASTSCAN[0] = True
OUT = '/dev/shm/pred/'; os.makedirs(OUT, exist_ok=True)
VX, VY = load('valid'); N = len(VX)
def run(path):
    ck = torch.load(path, weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); arch = cfg.pop('arch', 'std')
    if arch == 'wlob4':
        from agy_exp.models_v4 import WorldLOB4Net
        from agy_exp.train_wlob4 import predict_wlob4
        m = WorldLOB4Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); return predict_wlob4(m, VX, np.arange(N), bs=24, dev='cuda', chunk=2500, amp=True)
    if arch == 'wlob3':
        m = WorldLOB3Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); return predict_wlob3(m, VX, np.arange(N), bs=24, dev='cuda', chunk=2500, amp=True)
    if arch == 'wlob2':
        m = WorldLOB2Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); return predict_wlob2(m, VX, np.arange(N), bs=24, dev='cuda', chunk=2500, amp=True)
    q = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1)
    m = Net(ck['dscale'], **{**cfg, 'qtd': q}).cuda(); m.load_state_dict(ck['sd']); m.eval(); return predict(m, VX, np.arange(N), bs=32, chunk=5000)
VM = np.load(D + 'valid_m.npy', mmap_mode='r'); sp = splits(); yv = None
for a in sys.argv[1:]:
    n, p = a.split('=')
    if os.path.exists(OUT + n + '.npy'): print('skip', n, flush=True); continue
    t = time.time(); P = run(p)
    if yv is None: yv = np.asarray(VY[:]); vm = np.asarray(VM[:])
    s2 = score(yv[sp['v2']], P[sp['v2']], vm[sp['v2']])[0]; s1 = score(yv[sp['v1']], P[sp['v1']], vm[sp['v1']])[0]
    np.save(OUT + n + '.npy', P.astype(np.float16)); print(f'{n}: V1 {s1:.4f} V2 {s2:.4f}  ({time.time() - t:.0f}s)', flush=True)
