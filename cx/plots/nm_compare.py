"""Paired comparison of cached valid predictions (train-only models: all valid = new period) on scored / unscored / all rows, per regime
and large tick without c1. python plots/nm_compare.py REF1,REF2,.. NEW1,NEW2,.. [v2]  (paths to q_*.npz; same order = same seeds;
v2 = only V2 sequences, for production models that trained on V1)"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); C = np.load(D + 'lt_cluster_valid.npy')
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
ids = splits()['v2'] if sys.argv[3:] == ['v2'] else np.arange(len(U)); U, C, reg = U[ids], C[ids], reg[ids]; y = np.asarray(VY[ids])[:, 99:].astype(np.float32); m = np.asarray(VM[ids])[:, 99:].astype(np.float32)
SEL = [('ALL', np.ones(len(ids), bool))] + [(f'r{g}', reg == g) for g in range(4)] + [('r3noc1', (reg == 3) & (C != 1))]
def wp(pr, w, sel):
    o = []
    for t in range(2):
        yy = np.clip(y[sel][..., t], -2, 2).ravel(); pp = np.clip(pr[sel][..., t], -2, 2).ravel(); ww = (np.abs(yy) * w[sel].ravel()).astype(np.float64); s = ww.sum()
        my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s; o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
R, N = sys.argv[1].split(','), sys.argv[2].split(',')
ld = lambda f: np.load(f)['v'][ids][:, 99:].astype(np.float32)
for nm, w in [('scored', m), ('unscored', 1 - m), ('all', np.ones_like(m))]:
    print(f'== {nm} rows')
    rs = [ld(f) for f in R]; ns = [ld(f) for f in N]
    for k, (a, b) in enumerate(zip(rs, ns)):
        print(f'  seed pair {k}: ' + ' '.join(f'{s} {wp(b, w, sel) - wp(a, w, sel):+.4f}' for s, sel in SEL), flush=True)
    A = sum(rs) / len(rs); B = sum(ns) / len(ns)
    print(f'  ENSEMBLE ref ' + ' '.join(f'{s} {wp(A, w, sel):.4f}' for s, sel in SEL))
    print(f'  ENSEMBLE new ' + ' '.join(f'{s} {wp(B, w, sel):.4f}' for s, sel in SEL), flush=True)
    del rs, ns
