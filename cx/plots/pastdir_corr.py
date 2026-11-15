"""Rigorous check of the 'past event directions' signal: causal features = sums of feature-decoded directions of the last 1/3/10/25 i0 quote
changes (+ count of changes in last 200 rows). Residual correction of the model output fitted on HALF THE SEQUENCES (weighted least squares on y),
applied to the other half; metric = large-tick weighted Pearson (same as the competition, t0/t1 averaged). Models: train-only T12H pair (all valid
large-tick seqs) and recency proxy VAlx pair (V2 only)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); lt = np.load(D + 'lt_cluster_valid.npy'); v2 = set(splits()['v2'].tolist())
cf = np.load('/workspace/cx/plots/png/event_dir_coef.npy'); Wc, bc = cf[:-1], cf[-1]
def ld(n): return np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32)
MOD = {'T12H (train only)': (ld('T12H_s96') + ld('T12H_s197')) / 2, 'VAlx (recency proxy)': (ld('VAlx_s96') + ld('VAlx_s197')) / 2}
cache = {}
for i in np.where(lt >= 0)[0]:
    x = np.asarray(VX[i], np.float32); y = np.clip(np.asarray(VY[i], np.float32), -2, 2); m = np.asarray(VM[i]).copy(); m[:99] = False
    ch = np.where(x[:, 110] < -5)[0]; ch = ch[ch >= 2]
    if len(ch) < 2 or not m.any(): continue
    edir = np.sign(np.c_[x[ch, 0:44] - x[ch - 1, 0:44], x[ch, 0:44], x[ch - 1, 0:44]] @ Wc + bc)
    cs = np.r_[0, np.cumsum(edir)]; idx = np.arange(L); j = np.searchsorted(ch, idx, side='right')
    G = np.stack([cs[j] - cs[np.maximum(j - n, 0)] for n in (1, 3, 10, 25)], 1)
    cnt = np.searchsorted(ch, idx, side='right') - np.searchsorted(ch, idx - 200, side='right')
    cache[i] = (m, y, np.c_[G, cnt].astype(np.float32))
def wp(y, p):
    o = []
    for t in range(2):
        w = np.abs(y[:, t]); s = w.sum(); my, mp = (w * y[:, t]).sum() / s, (w * p[:, t]).sum() / s
        o.append((w * (y[:, t] - my) * (p[:, t] - mp)).sum() / np.sqrt((w * (y[:, t] - my) ** 2).sum() * (w * (p[:, t] - mp) ** 2).sum()))
    return np.mean(o)
for nm, P in MOD.items():
    ids = [i for i in cache if (nm.startswith('T12H') or i in v2)]
    Y = np.concatenate([cache[i][1][cache[i][0]] for i in ids]); Pm = np.concatenate([np.clip(P[i][cache[i][0]], -2, 2) for i in ids])
    Fx = np.concatenate([cache[i][2][cache[i][0]] for i in ids]); Sq = np.concatenate([np.full(cache[i][0].sum(), i) for i in ids])
    base = wp(Y, Pm); out = []
    for f in range(2):
        tr = (Sq % 2) == f; te = ~tr; Q = Pm.copy()
        for t in range(2):
            X = np.c_[Pm[:, t], Fx, Fx * Pm[:, t:t + 1], np.ones(len(Y))]; w = np.abs(Y[:, t])
            coef = np.linalg.lstsq(X[tr] * np.sqrt(w[tr])[:, None], Y[tr, t] * np.sqrt(w[tr]), rcond=None)[0]; Q[te, t] = X[te] @ coef
        Q0 = Pm.copy()
        for t in range(2):      # control: same fit with the model output only (affine recalibration)
            X0 = np.c_[Pm[:, t], np.ones(len(Y))]; w = np.abs(Y[:, t]); c0 = np.linalg.lstsq(X0[tr] * np.sqrt(w[tr])[:, None], Y[tr, t] * np.sqrt(w[tr]), rcond=None)[0]; Q0[te, t] = X0[te] @ c0
        out.append((wp(Y[te], Pm[te]), wp(Y[te], Q0[te]), wp(Y[te], Q[te])))
    print(f'{nm}: seqs {len(ids)} | large-tick corr per held-out half: ' + ' ; '.join(f'model {a:.4f} recal {b:.4f} +pastdir {c:.4f} ({c - b:+.4f})' for a, b, c in out))
