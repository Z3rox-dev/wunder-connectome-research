"""CAUSAL ONLINE RECALIBRATION test (diagnostic, uses TRUE past labels as a stand-in for labels reconstructable at inference):
for each row r the prediction is multiplied by a per-sequence scale fitted on rows <= r-lag of the same sequence
(metric-weighted LS of y on p, shrunk toward 1 with prior strength k, optional exponential forgetting).
If gains survive large lags they come from sequence-level magnitude adaptation, not from leaking the current label's future.
python plots/online_scale.py M1+M2+... """
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); from common import *
spec = sys.argv[1]; sys.argv = sys.argv[:1]
exec(open('/workspace/cx/plots/v2abs.py').read().split('G = [v2]')[0])
ns = spec.split('+'); P = sum(np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in ns) / len(ns)
allv = np.arange(len(U)); R = np.arange(L)
def wpc(y, p, w):
    ww = np.abs(y) * w; s = ww.sum(); my, mp = (ww * y).sum() / s, (ww * p).sum() / s
    return (ww * (y - my) * (p - mp)).sum() / np.sqrt((ww * (y - my) ** 2).sum() * (ww * (p - mp) ** 2).sum())
# global prior level of sum |y| p^2 per row (for shrinkage units)
def run(ids, lag, k, hl):
    Ys, Ps, Ws = [], [], []
    for i in ids:
        y = np.clip(np.asarray(VY[i], np.float32), -2, 2); p = np.clip(P[i], -2, 2); m = VM[i] * (R >= 99)
        a = np.abs(y) * (R >= 99)[:, None]
        num, den = a * y * p, a * p * p
        if hl:  # exponential forgetting via recursive filter
            d = 0.5 ** (1 / hl); cn = np.zeros_like(num); cd = np.zeros_like(den); sn = np.zeros(2); sd = np.zeros(2)
            for r in range(L): sn = sn * d + num[r]; sd = sd * d + den[r]; cn[r] = sn; cd[r] = sd
        else: cn, cd = np.cumsum(num, 0), np.cumsum(den, 0)
        cn = np.concatenate([np.zeros((lag, 2)), cn[:-lag]]); cd = np.concatenate([np.zeros((lag, 2)), cd[:-lag]])
        prior = k * 0.05  # ~ k rows' worth of |y| p^2 (typical |y|p^2 ~ .05)
        sc = (cn + prior) / (cd + prior); k_ = m > 0
        Ys.append(y[k_]); Ps.append((p * sc)[k_]); Ws.append(m[k_])
    y, p, w = map(np.concatenate, (Ys, Ps, Ws)); return np.mean([wpc(y[:, t], p[:, t], w) for t in range(2)])
groups = [('r3', allv[reg == 3]), ('r0', allv[reg == 0]), ('r2', allv[reg == 2])]
for name, ids in groups:
    base = run(ids, 1, 1e12, 0)
    print(f'{name} base {base:.4f}', flush=True)
    for lag in (200, 1000, 3000):
        for k in (200, 1000):
            print(f'   lag {lag:5d} prior {k:5d} cum   {run(ids, lag, k, 0) - base:+.4f}', flush=True)
    for hl in (2000, 5000):
        print(f'   lag  1000 prior  1000 hl {hl} {run(ids, 1000, 1000, hl) - base:+.4f}', flush=True)
