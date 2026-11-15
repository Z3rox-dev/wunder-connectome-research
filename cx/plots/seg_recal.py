"""Segment-wise affine recalibration of predictions (regime x rows-since-quote-change buckets), fitted on V1 (weighted LS, w=|y| on
scored rows), evaluated on V2 and on the train holdout (predicted-mask weights). usage: python plots/seg_recal.py <model>"""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import *
n = sys.argv[1]; z = np.load(f'/dev/shm/q_{n}.npz'); PV = z['v'].astype(np.float32); PH = z['h'].astype(np.float32)
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); yv = np.asarray(VY[:]); sp = splits()
X, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = sp['hold']; yh = np.asarray(Y[idh]); wh = np.asarray(PM[idh]).astype(np.float32)
UV = np.load(D + 'valid_unit.npy'); UT = np.load(D + 'train_unit.npy'); US = np.array((0.125, 0.241, 0.469, 0.657))
EDG = np.array([1, 3, 11, 51, 201])
def buckets(XX, idx, units):
    out = np.zeros((len(idx), L), np.int16)
    for k, g in enumerate(idx):
        ev = np.asarray(XX[g, :, 110], dtype=np.float32) < -5; last = np.maximum.accumulate(np.where(ev, np.arange(L), -10 ** 6))
        out[k] = np.argmin(np.abs(units[g] - US)) * 6 + np.searchsorted(EDG, np.arange(L) - last, side='right')
    return out
BV = buckets(VX, np.arange(1873), UV); BH = buckets(X, idh, UT); NB = 24
def fit(y, p, m, b):
    A = np.zeros((NB, 2, 2)); c = np.zeros((NB, 2))
    for t in (0, 1):
        for k in range(NB):
            s = m.astype(bool) & (b == k) if m.dtype != np.float32 else (m > 0) & (b == k)
            yy = np.clip(y[..., t][s], -2, 2); pp = np.clip(p[..., t][s], -2, 2); w = np.abs(yy) * (m[s] if m.dtype == np.float32 else 1)
            if w.sum() < 50: A[k, t] = (1, 0); continue
            M = np.stack([pp, np.ones_like(pp)], 1); sol = np.linalg.lstsq(M * np.sqrt(w)[:, None], yy * np.sqrt(w), rcond=None)[0]; A[k, t] = sol
    return A
def apply(p, b, A):
    q = p.copy()
    for t in (0, 1): q[..., t] = A[b, t, 0] * p[..., t] + A[b, t, 1]
    return q
v1, v2 = sp['v1'], sp['v2']
A = fit(yv[v1], PV[v1], VM[v1], BV[v1])
print(f'{n}: V2 {score(yv[v2], PV[v2], VM[v2])[0]:.5f} -> {score(yv[v2], apply(PV[v2], BV[v2], A), VM[v2])[0]:.5f} | holdout {score(yh, PH, wh)[0]:.5f} -> {score(yh, apply(PH, BH, A), wh)[0]:.5f}')
print('scale per bucket (t0), regime x since-bins [0,1-2,3-10,11-50,51-200,>200]:'); print(np.round(A[:, 0, 0].reshape(4, 6), 2))
