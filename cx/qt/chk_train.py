"""Does the per-regime quantile map / rotation estimated on VALID decode the TRAIN period exactly?  Sparsity of decoded increments (quotes unchanged, all columns inside body bins) train vs valid, i0 bid block."""
import numpy as np, sys, torch
from scipy.special import ndtr
D = '/workspace/cx/data/'; q = torch.load('/workspace/cx/runs/qtd.pt'); Lr = q['L'].numpy(); A = q['A'].numpy()[0]
for nm in ('valid', 'train'):
    X = np.load(D + f'{nm}_x.npy', mmap_mode='r'); R = np.load(D + f'{nm}_v32res.npy', mmap_mode='r'); u = np.load(D + f'{nm}_unit.npy'); rv = np.argmin(np.abs(u[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
    for r in range(4):
        idx = np.flatnonzero(rv == r); idx = idx[np.linspace(0, len(idx) - 1, 12).astype(int)]; sl = np.exp(Lr[r]); cum = np.r_[0, np.cumsum(sl)]; ns = []; n1 = 0; n2 = 0; n3 = 0; tot = 0
        for s in idx:
            x16 = np.asarray(X[s]).astype(np.float32); z = (x16[:, 22:33] + np.asarray(R[s, :, :11]).astype(np.float32)).astype(np.float64)
            P = ndtr(z) * 99.0; B = np.clip(np.floor(P), 0, 98).astype(int); n = (cum[B] + (P - B) * sl[B]) @ A; d = np.diff(n, axis=0)
            ev = (B[1:] == B[:-1]).all(1) & ((B[1:] >= 1) & (B[1:] <= 97)).all(1) & (x16[1:, 0:22] == x16[:-1, 0:22]).all(1) & (np.abs(d) > 0).any(1); d = d[ev]
            k = (np.abs(d) > 2e-3 * np.abs(d).max(1, keepdims=True)).sum(1); n1 += (k == 1).sum(); n2 += (k == 2).sum(); n3 += (k >= 3).sum(); tot += len(d)
        print(f'{nm} regime {r}: events {tot}: sources touched 1: {n1 / tot:.3f}  2: {n2 / tot:.3f}  3+: {n3 / tot:.3f}', flush=True)
