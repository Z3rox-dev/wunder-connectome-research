"""Global (pooled) Pearson: does shrinking the per-sequence LEVEL of the predictions help?  p' = p - lam * (causal running mean of p in
this sequence - global mean), causal (only past predictions of the same sequence).  Also the opposite (lam < 0 = amplify)."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); sp = splits()
Y = np.load(D + 'train_y.npy', mmap_mode='r'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = sp['hold']
E = np.load('/dev/shm/q_ENS_T12H3b.npz'); Pv, Ph = E['v'].astype(np.float32), E['h'].astype(np.float32)
def wp(y, p, w):
    o = []
    for t in range(2):
        yy = np.clip(y[:, t], -2, 2); pp = np.clip(p[:, t], -2, 2); ww = np.abs(yy) * w; s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
def runmean(p, tau):
    if tau == 0:   # expanding mean from row 0
        return np.cumsum(p, 0) / np.arange(1, len(p) + 1)[:, None]
    a = 1.0 / tau; out = np.empty_like(p); m = p[0].copy()
    for i in range(len(p)): m += a * (p[i] - m); out[i] = m
    return out
for tag, ids, YY, W, P in (('valid', np.arange(1873), VY, lambda i: VM[i], lambda j: Pv[j]), ('holdout', idh, Y, lambda i: np.asarray(PM[i], np.float32), lambda j: Ph[j])):
    rows = [(np.asarray(YY[i], np.float32), P(j), W(i) * (np.arange(L) >= 99)) for j, i in enumerate(ids)]
    g = np.concatenate([p[w > 0] for _, p, w in rows]).mean(0)
    base = wp(np.concatenate([y[w > 0] for y, _, w in rows]), np.concatenate([p[w > 0] for _, p, w in rows]), np.concatenate([w[w > 0] for _, _, w in rows]))
    print(f'== {tag}: base {base:.5f}')
    for tau in (0, 2000):
        RM = [runmean(p, tau) for _, p, _ in rows]
        for lam in (-0.25, 0.25, 0.5, 1.0):
            ys, ps, ws = [], [], []
            for (y, p, w), rm in zip(rows, RM):
                k = w > 0; ys.append(y[k]); ps.append((p - lam * (rm - g))[k]); ws.append(w[k])
            print(f'   running mean {"expanding" if tau == 0 else "ema " + str(tau):10s} lam {lam:+.2f}: {wp(np.concatenate(ys), np.concatenate(ps), np.concatenate(ws)) - base:+.5f}', flush=True)
