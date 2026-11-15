"""SCALE ORACLES on all valid (pseudo-future) for an average of cached predictions: how much of the pooled WP is lost to
cross-sequence / within-sequence MAGNITUDE miscalibration? Per-sequence (and per-block) least-squares scale of the prediction
fitted WITH labels = upper bound of a perfect magnitude (volatility) model.  python plots/scale_oracle.py M1+M2+...
Also per target t0/t1 and per regime."""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); from common import *
spec = sys.argv[1]; sys.argv = sys.argv[:1]
exec(open('/workspace/cx/plots/v2abs.py').read().split('G = [v2]')[0])
ns = spec.split('+'); P = sum(np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in ns) / len(ns)
def gather(ids, blk=0):
    Y, Pp, W, S = [], [], [], []
    for i in ids:
        m = VM[i] * (np.arange(L) >= 99); k = np.nonzero(m > 0)[0]
        Y.append(np.clip(np.asarray(VY[i], np.float32)[k], -2, 2)); Pp.append(np.clip(P[i][k], -2, 2)); W.append(m[k])
        S.append(i * 100 + (k // blk if blk else np.zeros_like(k)))
    return map(np.concatenate, (Y, Pp, W, S))
def wpc(y, p, w):
    ww = np.abs(y) * w; s = ww.sum(); my, mp = (ww * y).sum() / s, (ww * p).sum() / s
    return (ww * (y - my) * (p - mp)).sum() / np.sqrt((ww * (y - my) ** 2).sum() * (ww * (p - mp) ** 2).sum())
def oracle(y, p, w, g):
    # per-group weighted LS scale a_g = sum w|y| y p / sum w|y| p^2 (weights of the metric), applied, then global WP
    ww = np.abs(y) * w; u, inv = np.unique(g, return_inverse=True)
    num = np.bincount(inv, ww * y * p); den = np.bincount(inv, ww * p * p) + 1e-9; a = np.clip(num / den, 0, 10)
    return wpc(y, p * a[inv], w)
allv = np.arange(len(U))
for name, ids in [('all', allv)] + [(f'r{g}', allv[reg == g]) for g in range(4)]:
    y, p, w, s = gather(ids); y2, p2, w2, s2 = gather(ids, 2000)
    out = []
    for t in range(2):
        base = wpc(y[:, t], p[:, t], w); o_seq = oracle(y[:, t], p[:, t], w, s); o_blk = oracle(y2[:, t], p2[:, t], w2, s2)
        # sign-only check: |p| replaced by its mean (no magnitude info)
        sg = wpc(y[:, t], np.sign(p[:, t]) * np.abs(p[:, t]).mean(), w)
        out.append((base, o_seq, o_blk, sg))
    o = np.array(out)
    print(f'{name:4s} t0 {o[0,0]:.4f} t1 {o[1,0]:.4f} | mean {o[:,0].mean():.4f}  seq-scale oracle {o[:,1].mean():.4f} (+{o[:,1].mean()-o[:,0].mean():.4f})  '
          f'2000-row-block oracle {o[:,2].mean():.4f} (+{o[:,2].mean()-o[:,0].mean():.4f})  sign-only {o[:,3].mean():.4f}', flush=True)
