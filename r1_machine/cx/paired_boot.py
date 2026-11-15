"""Paired bootstrap over sequences for the global weighted Pearson (weights |y|, clip 2) of two models.
Per-sequence sufficient statistics -> resample sequences -> distribution of score(B) - score(A).
usage: python paired_boot.py A B [more models compared to A]   (uses /dev/shm/q_<name>.npz caches from eval_mix)"""
import sys, os, numpy as np
from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); yv = np.asarray(VY[:]); sp = splits()
X, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = sp['hold']; yh = np.asarray(Y[idh]); wh = np.asarray(PM[idh]).astype(np.float32)
def stats(y, p, m):
    """per sequence, per target: [sum w, sum w y, sum w p, sum w y^2, sum w p^2, sum w y p] with w = |y| * mask"""
    y = np.clip(y, -2, 2).astype(np.float64); p = np.clip(p, -2, 2).astype(np.float64); w = np.abs(y) * m[..., None] if m.ndim == 2 else np.abs(y) * m
    return np.stack([w.sum(1), (w * y).sum(1), (w * p).sum(1), (w * y * y).sum(1), (w * p * p).sum(1), (w * y * p).sum(1)], -1)   # (S, 2, 6)
def score_from(s):
    s = s.sum(0); W, Sy, Sp, Syy, Spp, Syp = [s[:, k] for k in range(6)]
    cov = Syp - Sy * Sp / W; vy = Syy - Sy * Sy / W; vp = Spp - Sp * Sp / W
    return float(np.mean(cov / np.sqrt(vy * vp)))
def load_q(n):
    z = np.load(f'/dev/shm/q_{n}.npz'); return z['v'].astype(np.float32), z['h'].astype(np.float32)
names = sys.argv[1:]; Q = {n: load_q(n) for n in names}; rng = np.random.default_rng(0); B = 2000
sets = {'V2': (yv[sp['v2']], VM[sp['v2']], lambda q: q[0][sp['v2']]), 'valid': (yv, VM, lambda q: q[0]), 'holdout': (yh, wh, lambda q: q[1])}
for tag, (y, m, get) in sets.items():
    S = {n: stats(y, get(Q[n]), m) for n in names}; ns = len(y); idx = rng.integers(0, ns, (B, ns))
    base = S[names[0]]
    for n in names[1:]:
        d = np.array([score_from(S[n][ii]) - score_from(base[ii]) for ii in idx]); obs = score_from(S[n]) - score_from(base)
        print(f'{tag:8s} {n:20s} - {names[0]:20s}: diff {obs:+.5f}  95% CI [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]  P(diff>0) {np.mean(d > 0):.2f}')
