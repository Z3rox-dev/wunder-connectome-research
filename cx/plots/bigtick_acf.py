"""Large tick: is the future move mean reverting w.r.t. the PAST move?  corr(direction now, direction k rows ago) and
corr(model residual now, direction k rows ago): a negative residual corr at lag k means unused mean reversion at that scale."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32)
UV = np.load(D + 'valid_unit.npy'); ids = np.flatnonzero(np.abs(UV - 0.657) < 0.03)
P = np.load('/dev/shm/q_ENS_HIER3.npz')['v'].astype(np.float32)
LAGS = (1, 10, 50, 200, 500, 1000, 2000, 5000)
acc = {k: np.zeros(6) for k in LAGS}  # sums for weighted corr: dir-dir and resid-dir
def add(a, b, w, s):
    s += np.array([w.sum(), (w * a).sum(), (w * b).sum(), (w * a * a).sum(), (w * b * b).sum(), (w * a * b).sum()])
def corr(s):
    n, sa, sb, saa, sbb, sab = s; ma, mb = sa / n, sb / n
    return (sab / n - ma * mb) / np.sqrt((saa / n - ma ** 2) * (sbb / n - mb ** 2))
accR = {k: np.zeros(6) for k in LAGS}; tot = np.zeros(2)
for i in ids:
    y = np.clip(np.asarray(VY[i], np.float32), -2, 2); p = np.clip(P[i], -2, 2); w = VM[i] * (np.arange(L) >= 99)
    d = y[:, 0] - y[:, 1]; r = d - (p[:, 0] - p[:, 1])
    # past direction = average direction over a window of k rows ending k rows ago (non-overlapping with the present target)
    cs = np.concatenate([[0], np.cumsum(d)])
    for k in LAGS:
        if k >= L - 100: continue
        t = np.arange(2 * k, L); past = (cs[t - k + 1] - cs[t - 2 * k + 1]) / k
        ww = np.ones(len(t)); add(d[t], past, ww, acc[k]); add(r[t], past, np.maximum(w[t], 0) + 1e-9, accR[k])
print('large tick, valid. direzione = t0 - t1 (positivo = il prezzo salira)')
print(' k righe | corr(direzione futura, direzione media delle k righe di k righe fa) | corr(errore del modello, idem)')
for k in LAGS: print(f' {k:6d} | {corr(acc[k]):+.3f} | {corr(accR[k]):+.3f}')
