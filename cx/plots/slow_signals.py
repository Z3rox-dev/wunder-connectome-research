"""SLOW SIGNALS for the direction of the next large-tick RUN, seen from far away (all valid large-tick seqs, train-only T12H pair).
Rows: 21+ rows before the next i0 quote change whose label is a run (max |t| >= 2 ticks); target = run direction sign(t0 - t1).
Signals: model p0-p1, decoded best-queue imbalance (now and EMA 50/200/1000), total decoded depth imbalance (now, EMA 200/1000),
best-queue order flow (EMA of queue changes off quote-change rows, 50/200/1000), past i0 event directions (sum of last 5/20, decoded),
i1 decoded event directions (sum over last 200/1000/5000 rows), i1 depth imbalance.  AUC per distance band; saves npz for the chart."""
import numpy as np, sys, torch
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.metrics import roc_auc_score
VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); lt = np.load(D + 'lt_cluster_valid.npy')
P = (np.load('/dev/shm/q_T12H_s96.npz')['v'].astype(np.float32) + np.load('/dev/shm/q_T12H_s197.npz')['v'].astype(np.float32)) / 2
um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
cf = np.load('/workspace/cx/plots/png/event_dir_coef.npy'); Wc, bc = cf[:-1], cf[-1]
def ema(v, n):
    a = 1.0 / n; o = np.empty_like(v); s = 0.0
    for t in range(len(v)): s += a * (v[t] - s); o[t] = s
    return o
def evdir(x, lo, col):            # decoded direction of each quote change of a block (same representation for i0 and i1)
    ch = np.where(np.abs(np.diff(x[:, lo:lo + 22], axis=0)).max(1) > 1e-6)[0] + 1 if col is None else np.where(x[:, col] < -5)[0]
    ch = ch[ch >= 1]; Fe = np.c_[x[ch, lo:lo + 44] - x[ch - 1, lo:lo + 44], x[ch, lo:lo + 44], x[ch - 1, lo:lo + 44]]
    return ch, np.sign(Fe @ Wc + bc)
NAMES = ['model p0-p1', 'QI now', 'QI ema50', 'QI ema200', 'QI ema1000', 'depth imb now', 'depth imb ema200', 'depth imb ema1000',
         'queue flow ema50', 'queue flow ema200', 'queue flow ema1000', 'i0 last 5 moves', 'i0 last 20 moves', 'i1 moves 200 rows', 'i1 moves 1000 rows',
         'i1 moves 5000 rows', 'i1 depth imb ema1000']
rec = {n: [] for n in NAMES}; lab, dist, sq = [], [], []
seqs = np.where(lt >= 0)[0]
for si, i in enumerate(seqs):
    x = np.asarray(VX[i], np.float32); y = np.asarray(VY[i], np.float32); yt = np.round(y / 0.657)
    ch = np.where(x[:, 110] < -5)[0]
    if len(ch) < 30: continue
    idx = np.arange(L); j = np.searchsorted(ch, idx, side='right'); nxt = np.where(j < len(ch), ch[np.minimum(j, len(ch) - 1)] - idx, 99999)
    run = np.abs(yt).max(1) >= 2; d = np.sign(yt[:, 0] - yt[:, 1])
    rows = np.where((nxt > 20) & (nxt < 99999) & run & (d != 0) & (idx >= 2000))[0][::5]
    if not len(rows): continue
    with torch.no_grad(): xt = torch.from_numpy(x)[None]; u = um(xt, xt[:, 0]).numpy()[0]
    qi = u[:, 4] - u[:, 54]; dep = u[:, 0:11].sum(1) - u[:, 44:55].sum(1); dep1 = u[:, 88:99].sum(1) - u[:, 132:143].sum(1)
    flow = np.r_[0, np.diff(u[:, 4]) - np.diff(u[:, 54])]; flow[ch] = 0; flow[np.minimum(ch + 1, L - 1)] = 0
    c0, e0 = evdir(x, 0, 110); cs0 = np.r_[0, np.cumsum(e0)]; k0 = np.searchsorted(c0, idx, side='right')
    c1, e1 = evdir(x, 52, None); cs1 = np.r_[0, np.cumsum(e1)]; k1 = lambda w: cs1[np.searchsorted(c1, idx, side='right')] - cs1[np.searchsorted(c1, idx - w, side='right')]
    sig = [P[i][:, 0] - P[i][:, 1], qi, ema(qi, 50), ema(qi, 200), ema(qi, 1000), dep, ema(dep, 200), ema(dep, 1000), ema(flow, 50), ema(flow, 200), ema(flow, 1000),
           cs0[k0] - cs0[np.maximum(k0 - 5, 0)], cs0[k0] - cs0[np.maximum(k0 - 20, 0)], k1(200), k1(1000), k1(5000), ema(dep1, 1000)]
    for n, v in zip(NAMES, sig): rec[n].append(v[rows])
    lab.append(d[rows] > 0); dist.append(nxt[rows]); sq.append(np.full(len(rows), i))
    if si % 100 == 0: print(si, len(seqs), flush=True)
lab, dist, sq = np.concatenate(lab), np.concatenate(dist), np.concatenate(sq); R = {n: np.concatenate(rec[n]) for n in NAMES}
print(f'far run rows {len(lab)}  UP share {lab.mean():.3f}')
bands = [(21, 75), (76, 200), (201, 99999)]
out = {}
for n in NAMES:
    a = []
    for lo, hi in bands:
        k = (dist >= lo) & (dist <= hi); r = roc_auc_score(lab[k], R[n][k]); a.append(r)
    out[n] = np.array(a); print(f'  {n:22s} AUC 21-75 {a[0]:.3f}  76-200 {a[1]:.3f}  200+ {a[2]:.3f}')
np.savez('/workspace/cx/plots/png/slow_signals.npz', lab=lab, dist=dist, sq=sq, **{f'auc|{n}': out[n] for n in NAMES}, **{f'v|{n}': R[n] for n in NAMES})
print('saved')
