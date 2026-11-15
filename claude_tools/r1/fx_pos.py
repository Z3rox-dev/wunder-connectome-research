"""Calibration by POSITION inside the sequence on the hold judge (soft mask): per regime and position bucket, weight share, correlation and the best amplitude factor
(slope of y on p in the bucket divided by the slope on the whole regime).  usage: fx_pos.py REG NAME:w [NAME:w ...]"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj
reg = int(sys.argv[1]); mix = [a.split(':') for a in sys.argv[2:]]
y, w, cell = fx_hj.base(); ii = np.flatnonzero(fx_hj.RH == reg)
P = sum(float(wt) * np.load(fx_hj.PH + n + '.npy', mmap_mode='r')[ii].astype(np.float32) for n, wt in mix); Y = y[ii]; W = w[ii]
ED = [99, 300, 1000, 3000, 8000, 20000]; pos = np.arange(20000)
def st(m):
    o = []
    for t in (0, 1):
        ww = W * m[None, :]; s = ww.sum(); yy = Y[..., t]; pp = P[..., t]; my = (ww * yy).sum() / s; mp = (ww * pp).sum() / s
        cov = (ww * (yy - my) * (pp - mp)).sum() / s; vp = (ww * (pp - mp) ** 2).sum() / s; vy = (ww * (yy - my) ** 2).sum() / s; o.append((cov / np.sqrt(vp * vy), cov / vp, s))
    return o
allm = (pos >= 99).astype(np.float32); g = st(allm); print(f'r{reg} hold, {len(ii)} pieces; whole regime: corr t0 {g[0][0]:.4f} t1 {g[1][0]:.4f}  slope t0 {g[0][1]:.3f} t1 {g[1][1]:.3f}')
for a, b in zip(ED[:-1], ED[1:]):
    m = ((pos >= a) & (pos < b)).astype(np.float32); r = st(m)
    print(f'  rows {a:5d}-{b:5d}: weight share {r[0][2] / g[0][2]:.3f}   corr {np.mean([r[0][0], r[1][0]]):.4f}   best amplitude factor t0 {r[0][1] / g[0][1]:.3f} t1 {r[1][1] / g[1][1]:.3f}')
