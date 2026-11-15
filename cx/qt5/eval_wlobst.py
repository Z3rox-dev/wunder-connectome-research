"""Out-of-period judge: WLOB2ST (agy WorldLOB2 recipe, train period only) vs solo-train QD members, scored on ALL valid (official metric, all regimes + r3 clusters)."""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
import common
from common import *
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.train_wlob2 import predict_wlob2
FASTSCAN[0] = True
Q = '/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/q/'
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); yv = np.asarray(VY[:]).astype(np.float32)
U = np.load(D + 'valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); C_ = np.load(D + 'lt_cluster_valid.npy')
cells = [('ALL', rv >= 0)] + [(f'r{k}', rv == k) for k in range(4)] + [('r3noc1', (rv == 3) & (C_ != 1)), ('c1', (rv == 3) & (C_ == 1))]
sc = lambda p: np.array([score(yv[s], p[s], VM[s])[0] for _, s in cells])
def load_wl(n):
    ck = torch.load(f'agy_exp/runs/{n}.pt', weights_only=False, map_location='cpu')
    cfg = dict(ck['cfg']); cfg.pop('arch', None); m = WorldLOB2Net(ck['dscale'], **cfg).cuda()
    m.load_state_dict(ck['sd']); m.eval(); return m
CT = {s: np.load(Q + f'q_QD_s{s}.npz')['v'].astype(np.float32) for s in (300, 400, 500)}
NW = {}
for s in (300, 400, 500):
    f = f'agy_exp/runs/WLOB2ST_s{s}.pt'
    if os.path.exists(f):
        try: NW[s] = predict_wlob2(load_wl(f'WLOB2ST_s{s}'), VX, np.arange(1873), bs=16, dev='cuda', chunk=2500, amp=True)
        except Exception as e: print('load/predict failed', s, repr(e)[:300])
print(' ' * 22 + ' '.join(f'{n:>8s}' for n, _ in cells))
for s, p in CT.items(): print(f'QD_s{s:<17}' + ' '.join(f'{v:8.4f}' for v in sc(p)))
for s, p in NW.items(): print(f'WLOB2ST_s{s:<12}' + ' '.join(f'{v:8.4f}' for v in sc(p)))
if NW:
    a = np.mean([sc(p) for p in CT.values()], 0); b = np.mean([sc(p) for p in NW.values()], 0)
    print(f'{"singles NEW - CTL":<22}' + ' '.join(f'{v:+8.4f}' for v in b - a))
    ea = sc(sum(CT.values()) / len(CT)); eb = sc(sum(NW.values()) / len(NW)); em = sc((sum(CT.values()) / len(CT) + sum(NW.values()) / len(NW)) / 2)
    print(f'{"ENS CTL":<22}' + ' '.join(f'{v:8.4f}' for v in ea)); print(f'{"ENS NEW":<22}' + ' '.join(f'{v:8.4f}' for v in eb))
    print(f'{"ENS NEW - ENS CTL":<22}' + ' '.join(f'{v:+8.4f}' for v in eb - ea)); print(f'{"MIX 50/50 - ENS CTL":<22}' + ' '.join(f'{v:+8.4f}' for v in em - ea))
