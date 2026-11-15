"""Large tick: minGRU (4 LE8T train-only) vs LRU (3 LE8LRUT train-only) on unseen valid, by sub-market cluster (c0/c1/c2) and by rows since
the last i0 price event (a6 sentinel col 110 < -5): where exactly does long memory pay?"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); C = np.load(D + 'lt_cluster_valid.npy')
U = np.load(D + 'valid_unit.npy'); ids = np.flatnonzero(np.abs(U - .657) < .01)
ld = lambda fs: sum(np.load(f)['v'][ids].astype(np.float32) for f in fs) / len(fs)
G = ld([f'/dev/shm/q_LE8T_s{s}.npz' for s in (700, 800, 900, 1000)]); R = ld([f'/dev/shm/q_LE8LRUT_s{s}.npz' for s in (96, 197, 300)])
ys, gs, rs, ags, cs = [], [], [], [], []
for k, i in enumerate(ids):
    x = np.asarray(VX[i][:, 110], np.float32); ev = x < -5; pos = np.where(ev, np.arange(L), -10**6); last = np.maximum.accumulate(pos); age = np.arange(L) - last
    m_ = np.asarray(VM[i]) > 0; m_[:99] = False; y = np.clip(np.asarray(VY[i], np.float32), -2, 2)
    ys.append(y[m_]); gs.append(G[k][m_]); rs.append(R[k][m_]); ags.append(age[m_]); cs.append(np.full(m_.sum(), C[i]))
y, g, r, ag, c = (np.concatenate(a) for a in (ys, gs, rs, ags, cs))
def wp(s, p):
    o = []
    for t in range(2):
        yy = y[s, t]; pp = np.clip(p[s, t], -2, 2); ww = np.abs(yy); S = ww.sum(); my, mp = (ww * yy).sum() / S, (ww * pp).sum() / S
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
bins = [(0, 10), (10, 64), (64, 200), (200, 1000), (1000, 10**7)]
for cl in (0, 1, 2):
    print(f'== cluster c{cl}  (weight share {np.abs(y[c == cl]).sum() / np.abs(y).sum():.3f})')
    for a, b in bins:
        s = (c == cl) & (ag >= a) & (ag < b)
        if s.sum() < 500: continue
        print(f'  age {a:>5}-{b:<7} w {np.abs(y[s]).sum() / np.abs(y[c == cl]).sum():.3f}  minGRU {wp(s, g):.4f}  LRU {wp(s, r):.4f}  diff {wp(s, r) - wp(s, g):+.4f}')
