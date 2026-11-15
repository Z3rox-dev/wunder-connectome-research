"""Volume-scale test with IN-PERIOD members (11-10): V2 rows from QDF members (train + V1 x3), V1 rows from QDW members (train + V2 x3); all book and traded volumes of i0 x c0 and of i1 x c1.
Decides whether the gain seen with solo-train members (volumes x 0.7 -> +.0010) is the train -> valid drift (then it vanishes here) or a real test-time lever."""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
from common import *
from mirror import MirrorT
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); yv = np.asarray(VY[:]); MT = MirrorT().cuda(); sp = splits(); N = len(VX)
U = np.load(D + 'valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); v2 = np.zeros(N, bool); v2[sp['v2']] = True
CF = [(1.0, 1.0), (0.7, 0.7), (0.5, 0.5), (1.4, 1.4), (0.7, 1.0), (1.0, 0.7)] if len(sys.argv) < 2 else [tuple(float(v) for v in a.split(',')) for a in sys.argv[1:]]
@torch.no_grad()
def resc(x, r, cs):
    y = x.clone()
    for rr in torch.unique(r).tolist():
        s = r == rr; xs = x[s]; ys = xs.clone()
        for lo, cc in ((0, cs[0]), (52, cs[1])):
            if cc == 1.0: continue
            for sd in (0, 1):
                bb = (0 if lo == 0 else 2) + sd; a = lo + 22 + 11 * sd; n = MT.dec(MT.wq[rr], xs[..., a:a + 11]) @ MT.VA[bb]; o = MT.enc('w', rr, (n * cc) @ MT.VA[bb].T).to(x.dtype); ys[..., a:a + 11] = torch.where(torch.isfinite(o), o, xs[..., a:a + 11])
            w = MT.dec(MT.vG[rr], xs[..., lo + 48:lo + 52]) @ MT.Qv; o = MT.enc('v', rr, (w * cc) @ MT.Qv.T).to(x.dtype); ys[..., lo + 48:lo + 52] = torch.where(torch.isfinite(o), o, xs[..., lo + 48:lo + 52])
        y[s] = ys
    return y
def ld(n):
    ck = torch.load(f'runs/{n}.pt', weights_only=False); cfg = dict(ck['cfg']); cfg.setdefault('qtd', 1); m = Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); return m
P = {c: np.zeros((N, L, 2), np.float16) for c in CF}
for part, names in ((np.flatnonzero(v2), ['QDF_s96', 'QDF_s197', 'QDF_s300']), (np.flatnonzero(~v2), ['QDW_s96', 'QDW_s197', 'QDW_s300'])):
    MS = [ld(n) for n in names]
    for i in range(0, len(part), 16):
        idx = part[i:i + 16]; x0 = torch.from_numpy(np.asarray(VX[idx])).cuda().float(); rr = torch.from_numpy(rv[idx]).cuda()
        for c in CF:
            x = x0 if c == (1.0, 1.0) else resc(x0, rr, c).half().float(); pn = 0
            for m in MS:
                m.feat.um.reg_r = rr; st = None; ps = []
                for t in range(0, L, 5000):
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): o, st = Net.forward(m, x[:, t:t + 5000], st)
                    ps.append(o.float()[..., :2])
                pn = pn + torch.cat(ps, 1)
            P[c][idx] = (pn / len(MS)).cpu().numpy().astype(np.float16)
        if i % 320 == 0: print('part', names[0][:3], i, len(part), flush=True)
    del MS; torch.cuda.empty_cache()
cells = [('ALL', np.ones(N, bool)), ('V2', v2), ('V1', ~v2)] + [(f'r{k}', rv == k) for k in range(4)] + [(f'r{k}V{2 - h}', (rv == k) & (v2 == (h == 0))) for k in range(4) for h in (0, 1)]
sc = lambda p, s: score(yv[s], p[s].astype(np.float32), VM[s])[0]; S = {c: np.array([sc(P[c], s) for _, s in cells]) for c in CF}
print(' ' * 22 + ' '.join(f'{n:>7s}' for n, _ in cells))
for c in CF: print(f'i0 x{c[0]:<4} i1 x{c[1]:<4}     ' + ' '.join(f'{v:7.4f}' for v in S[c])); print(' ' * 14 + 'diff    ' + ' '.join(f'{v:+7.4f}' for v in S[c] - S[CF[0]]))
# honest selection: per regime the best config on one half, applied to the other half
PS = P[CF[0]].astype(np.float32).copy(); ch = {}
for k in range(4):
    for h, (fit, app) in enumerate(((~v2, v2), (v2, ~v2))):
        sf = fit & (rv == k); best = max(CF, key=lambda c: sc(P[c], sf)); ch[(k, h)] = best; sa = app & (rv == k); PS[sa] = P[best][sa].astype(np.float32)
print('chosen per regime (fit V1 -> apply V2, fit V2 -> apply V1):', ch)
print('cross-selected        ' + ' '.join(f'{sc(PS, s):7.4f}' for _, s in cells)); print(' ' * 14 + 'diff    ' + ' '.join(f'{sc(PS, s) - S[CF[0]][i]:+7.4f}' for i, (_, s) in enumerate(cells)))
