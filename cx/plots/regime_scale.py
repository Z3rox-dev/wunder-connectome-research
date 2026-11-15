"""Pooled (global) weighted Pearson depends on the RELATIVE prediction scale across tick regimes.  How much would a per-regime
scale (oracle, fitted on the same set) gain in valid vs in train-holdout (a different period)?  Large gain on holdout -> the
right per-regime scale shifts with the period -> a lever for the test (tunable with public-LB probes)."""
import sys, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); sp = splits()
X, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = sp['hold']
UV = np.load(D + 'valid_unit.npy'); UT = np.load(D + 'train_unit.npy'); UN = np.array([0.125, 0.241, 0.469, 0.657])
E = np.load('/dev/shm/q_ENS_T12H3b.npz')
def gather(XX, YY, ids, W, P, U):
    y, p, w, r = [], [], [], []
    for j, i in enumerate(ids):
        m = np.asarray(W[i], np.float32) * (np.arange(L) >= 99); s = m > 0.0
        y.append(np.clip(np.asarray(YY[i], np.float32)[s], -2, 2)); p.append(np.clip(P[j][s].astype(np.float32), -2, 2)); w.append(m[s])
        r.append(np.full(s.sum(), np.argmin(np.abs(UN - U[i])), np.int8))
    return np.concatenate(y), np.concatenate(p), np.concatenate(w), np.concatenate(r)
def wp(y, p, w):
    o = []
    for t in range(2):
        ww = np.abs(y[:, t]) * w; s = ww.sum(); my, mp = (ww * y[:, t]).sum() / s, (ww * p[:, t]).sum() / s
        o.append((ww * (y[:, t] - my) * (p[:, t] - mp)).sum() / np.sqrt((ww * (y[:, t] - my) ** 2).sum() * (ww * (p[:, t] - mp) ** 2).sum()))
    return np.mean(o)
sets = {'valid': gather(VX, VY, np.arange(1873), VM, E['v'], UV), 'holdout': gather(X, Y, idh, PM, E['h'], UT)}
fits = {}
for nm, (y, p, w, r) in sets.items():
    base = wp(y, p, w)
    def f(z):
        s = np.exp(np.r_[0.0, z])[r][:, None]; return -wp(y, p * s, w)
    res = minimize(f, np.zeros(3), method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-7)); sc = np.exp(np.r_[0.0, res.x]); fits[nm] = sc
    sh = np.array([(np.abs(y[r == k]) * w[r == k][:, None]).sum() for k in range(4)]); sh = sh / sh.sum()
    print(f'{nm:8s} base {base:.5f} | oracle per-regime scale {-res.fun:.5f} ({-res.fun - base:+.5f}) | scales (rel. to unit .125) {np.round(sc, 3)} | weight share {np.round(sh, 3)}')
for a, b in (('holdout', 'valid'), ('valid', 'holdout')):
    y, p, w, r = sets[b]; s = fits[a][r][:, None]
    print(f'scales fitted on {a} applied to {b}: {wp(y, p * s, w) - wp(y, p, w):+.5f}')
