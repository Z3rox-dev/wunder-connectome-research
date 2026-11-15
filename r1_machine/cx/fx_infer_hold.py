"""r1: PyTorch predictions (training path, amp bf16) of honest checkpoints on the 400 held-out TRAIN pieces -> /dev/shm/pred_hold/T_NAME.npy (400, 20000, 2) float16.
usage: infer_hold.py NAME=path [NAME=path ...]"""
import sys, os, time, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
import common
from common import *
FASTSCAN[0] = True
OUT = '/dev/shm/pred_hold/'; os.makedirs(OUT, exist_ok=True)
TX, TY = load('train'); hold = np.sort(splits()['hold'])
def run(path):
    ck = torch.load(path, weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); arch = cfg.pop('arch', 'std')
    if arch == 'wlob5':
        from agy_exp.models_v5 import WorldLOB5Net
        from agy_exp.train_wlob5 import predict_wlob5
        m = WorldLOB5Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd'], strict=True); m.eval(); return predict_wlob5(m, TX, hold, bs=16, dev='cuda', chunk=2500, amp=True, mir=None)
    if arch == 'wlob4':
        from agy_exp.models_v4 import WorldLOB4Net
        from agy_exp.train_wlob4 import predict_wlob4
        m = WorldLOB4Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); return predict_wlob4(m, TX, hold, bs=24, dev='cuda', chunk=2500, amp=True)
    if arch == 'wlob3':
        from agy_exp.models_v3 import WorldLOB3Net
        from agy_exp.train_wlob3 import predict_wlob3
        m = WorldLOB3Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); return predict_wlob3(m, TX, hold, bs=24, dev='cuda', chunk=2500, amp=True)
    if arch == 'wlob2':
        from agy_exp.models_v2 import WorldLOB2Net
        from agy_exp.train_wlob2 import predict_wlob2
        m = WorldLOB2Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); return predict_wlob2(m, TX, hold, bs=24, dev='cuda', chunk=2500, amp=True)
    q = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1)
    m = Net(ck['dscale'], **{**cfg, 'qtd': q}).cuda(); m.load_state_dict(ck['sd']); m.eval(); return predict(m, TX, hold, bs=32, chunk=5000)
for a in sys.argv[1:]:
    n, p = a.split('=')
    if os.path.exists(OUT + 'T_' + n + '.npy'): print('skip', n, flush=True); continue
    t = time.time()
    try:
        P = run(p); np.save(OUT + 'T_' + n + '.npy', P.astype(np.float16)); print(f'{n}: done ({time.time() - t:.0f}s)', flush=True)
    except Exception as e:
        print(f'{n}: FAIL {repr(e)[:300]}', flush=True)
print('INFER_HOLD_DONE', flush=True)
