"""User idea (observatory): does the prediction track DOWN target moves worse than UP moves? Diagnostics on V2 (recency-proxy models)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); sp = splits(); v2 = sp['v2']
U = np.load(D + 'valid_unit.npy'); UN = np.array([0.125, 0.241, 0.469, 0.657]); reg = np.argmin(np.abs(U[:, None] - UN[None]), 1)
def load(n): return np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32)
A = (load('VAkr_s96') + load('VAkr_s197')) / 2; B = (load('VAlx_s96') + load('VAlx_s197')) / 2
P = np.where((reg == 3)[:, None, None], B, A)
rows = []  # per scored row: seq, regime, t, y, p, w, dir of last target change (+1/-1/0), rows since that change, size of that change
for i in v2:
    y = np.asarray(VY[i], np.float32); m = VM[i] * (np.arange(L) >= 99)
    for t in range(2):
        yt = y[:, t]; ch = np.r_[False, yt[1:] != yt[:-1]]; d = np.r_[0, np.diff(yt)]
        idx = np.where(ch, np.arange(L), -1); last = np.maximum.accumulate(idx)
        lastd = np.where(last >= 0, d[np.maximum(last, 0)], 0.); since = np.where(last >= 0, np.arange(L) - last, 9999)
        k = m > 0
        rows.append(np.c_[np.full(k.sum(), i), np.full(k.sum(), reg[i]), np.full(k.sum(), t), yt[k], P[i][k, t], m[k], np.sign(lastd[k]), since[k], lastd[k]])
R = np.concatenate(rows); seq, rg, tt, y, p, w, dr, since, dsz = R.T
y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); W = np.abs(y) * w
def corr(mask):
    yy, pp, ww = y[mask], p[mask], W[mask]; s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
    return (ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum())
def score(pp):
    o = []
    for t in range(2):
        k = tt == t; yy, ww, q = y[k], W[k], pp[k]; s = ww.sum(); my, mq = (ww * yy).sum() / s, (ww * q).sum() / s
        o.append((ww * (yy - my) * (q - mq)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (q - mq) ** 2).sum()))
    return np.mean(o)
print(f'V2 routed proxy score {score(p):.5f}  rows {len(y)}')
print('\n1) by sign of TRUE target (weighted): share of weight, mean y, mean p, slope p~y (through origin), mean |err|/|y|')
for r in range(4):
    for s, nm in ((1, 'y>0'), (-1, 'y<0')):
        k = (rg == r) & (np.sign(y) == s); ww = W[k]
        print(f' reg{r} {nm}: wshare {ww.sum() / W[rg == r].sum():.3f}  y {np.average(y[k], weights=ww):+.3f}  p {np.average(p[k], weights=ww):+.3f}  slope {np.sum(ww * p[k] * y[k]) / np.sum(ww * y[k] ** 2):.3f}  relerr {np.average(np.abs(p[k] - y[k]) / np.abs(y[k]), weights=ww):.3f}')
print('\n2) by direction of the LAST target change (up / down / none yet): weighted mean abs error and slope, rows <=20 vs >20 after the change')
for r in range(4):
    for s, nm in ((1, 'up  '), (-1, 'down')):
        for lo, hi in ((0, 20), (21, 9998)):
            k = (rg == r) & (dr == s) & (since >= lo) & (since <= hi); ww = W[k]
            if ww.sum() == 0: continue
            print(f' reg{r} last {nm} since {lo:>2}-{hi:<4}: wshare {ww.sum() / W[rg == r].sum():.3f}  mae {np.average(np.abs(p[k] - y[k]), weights=ww):.3f}  slope {np.sum(ww * p[k] * y[k]) / np.sum(ww * y[k] ** 2):.3f}')
print('\n3) sign-asymmetric recalibration p -> a*p+ + b*p- per regime, 2-fold over V2 sequences (fit half, apply other half)')
half = (seq % 2).astype(int); best = p.copy()
for f in range(2):
    fit, app = half == f, half != f
    for r in range(4):
        kf = fit & (rg == r); ka = app & (rg == r); grid = np.linspace(0.7, 1.4, 29); sc = []
        for g in grid:
            q = p.copy(); q[kf & (p < 0)] *= g
            sc.append(score(np.where(kf | ~(rg == r) & fit, q, p)) if False else None)
print(' (see section 4)')
print('\n4) direct test: scale negative predictions by g in ONE regime, everything else unchanged; V2 halves A/B')
for r in range(4):
    out = []
    for g in (0.8, 0.9, 1.1, 1.25):
        q = p.copy(); k = (rg == r) & (p < 0); q[k] *= g
        out.append(f'g{g}: {score(q) - score(p):+.5f} (A {score(np.where(half == 0, q, p)) - score(p):+.5f} B {score(np.where(half == 1, q, p)) - score(p):+.5f})')
    print(f' reg{r} ' + '  '.join(out))
