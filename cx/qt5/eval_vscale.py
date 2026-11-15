"""Is the model (and the market) invariant to the volume scale?  Members on 100 valid sequences with all volumes x c.  usage: python eval_vscale.py MIR.npz NAME1,NAME2,..."""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
from common import *
from mirror import MirrorT
z = np.load(sys.argv[1]); I = z['idx']; names = sys.argv[2].split(','); VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:])[I]; yv = np.asarray(VY[I]).astype(np.float32); XO = np.asarray(VX[I]); MT = MirrorT().cuda()
U = np.load(D + 'valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)[I]; CS = [1.0, 0.999, 0.5, 0.7, 0.85, 1.2, 1.4, 2.0]
@torch.no_grad()
def run(m, X, c):
    out = np.zeros((len(X), X.shape[1], 2), np.float32)
    for i in range(0, len(X), 16):
        x = torch.from_numpy(np.asarray(X[i:i + 16])).cuda().float(); rr = torch.from_numpy(rv[i:i + 16]).cuda()
        if c != 1.0: x = MT.rescale(x, rr, torch.full((len(rr),), c, device='cuda')).half().float()
        st = None; ps = []; m.feat.um.reg_r = rr
        for t in range(0, x.shape[1], 5000):
            with torch.autocast('cuda', dtype=torch.bfloat16): o, st = Net.forward(m, x[:, t:t + 5000], st)
            ps.append(o.float()[..., :2])
        out[i:i + 16] = torch.cat(ps, 1).cpu().numpy()
    return out
P = {c: 0 for c in CS}
for n in names:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); cfg = dict(ck['cfg']); cfg.setdefault('qtd', 1); m = Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval()
    for c in CS: P[c] = P[c] + run(m, XO, c) / len(names)
    del m; torch.cuda.empty_cache()
cells = [('ALL', np.ones(len(I), bool))] + [(f'r{k}', rv == k) for k in range(4)]; sc = lambda p: np.array([score(yv[s], np.ascontiguousarray(p[s]), VM[s])[0] for _, s in cells]); a = sc(P[1.0])
print(' ' * 30 + ' '.join(f'{n:>8s}' for n, _ in cells))
for c in CS: print(f'volumes x {c:<5}                ' + ' '.join(f'{v:8.4f}' for v in sc(P[c])) + '   | diff ' + ' '.join(f'{v:+.4f}' for v in sc(P[c]) - a))
for cs_ in ((0.85, 1.2), (0.7, 1.4), (0.5, 2.0)): p = (P[1.0] + P[cs_[0]] + P[cs_[1]]) / 3; print(f'average of x1, x{cs_[0]}, x{cs_[1]}:       ' + ' '.join(f'{v:8.4f}' for v in sc(p)) + '   | diff ' + ' '.join(f'{v:+.4f}' for v in sc(p) - a))
