"""Diagnostic: on large-tick scored valid rows with saturated i0 volume columns, does a causal 1-sparse 'censored' filter of the unmixed
components predict the next-event side (bid vs ask family) better than the plain (clip-biased) unmixing? Feature = best bid queue
(bid comp 4) minus best ask queue (ask comp 10)."""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import *
from sklearn.metrics import roc_auc_score
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); UV = np.load(D + 'valid_unit.npy')
big = np.flatnonzero(np.abs(UV - 0.657) < 0.03)[:250]
def params(f):
    d = torch.load(f, weights_only=False); C = 11; K, a, b = d['K'], d['a'], d['b']
    sl = (torch.nn.functional.softplus(d['theta']) + 0.02).numpy(); cum = np.concatenate([np.zeros((C, 1)), np.cumsum(sl, 1)], 1) * (b - a) / K
    W = d['W'].numpy().astype(np.float64); return dict(sl=sl, cum=cum, K=K, a=a, b=b, W=W, A=np.linalg.inv(W), lo=d['cols'][0])
PB, PA = params('runs/pnl_22_33.pt'), params('runs/pnl_33_44.pt')
def g(p, z):
    u = np.clip((z - p['a']) / (p['b'] - p['a']) * p['K'], 0, p['K'] - 1e-4); j = np.floor(u).astype(int); fr = u - j; c = np.arange(11)[None]
    return p['cum'][c, j] + fr * p['sl'][c, j] * (p['b'] - p['a']) / p['K']
def run(p, z):
    """z (T,11) raw block -> plain s (T,11) and filtered s (T,11)"""
    G = g(p, z); S = G @ p['W'].T; clip = np.abs(z) >= 2.32; F = S.copy(); A = p['A']
    for t in range(1, len(z)):
        cu = ~(clip[t] | clip[t - 1])
        if not (clip[t].any() or clip[t - 1].any()): F[t] = S[t]; continue
        dg = (G[t] - G[t - 1])[cu]
        if not cu.any() or np.abs(dg).max() < 1e-9: F[t] = F[t - 1]; continue
        Au = A[cu]; nrm = (Au * Au).sum(0) + 1e-12; ak = (Au * dg[:, None]).sum(0) / nrm; res = ((dg[:, None] - Au * ak[None]) ** 2).sum(0)
        k = int(np.argmin(res)); F[t] = F[t - 1]; F[t, k] += ak[k]
    return S, F, clip.any(1)
rows = []
for gi in big:
    m = np.asarray(VM[gi]).copy(); m[:99] = False
    if not m.any(): continue
    x = np.asarray(VX[gi], dtype=np.float64); y = np.round(np.asarray(VY[gi]) / 0.657).astype(int); fam = np.sign(y[:, 0] - y[:, 1])
    Sb, Fb, cb = run(PB, x[:, 22:33]); Sa, Fa, ca = run(PA, x[:, 33:44])
    k = m & (fam != 0)
    rows.append(np.c_[fam[k], Sb[k, 4] - Sa[k, 10], Fb[k, 4] - Fa[k, 10], (cb | ca)[k]])
R = np.concatenate(rows); lab = R[:, 0] > 0; sat = R[:, 3] > 0
for nm, sel in (('all scored rows', np.ones(len(R), bool)), ('saturated rows', sat), ('unsaturated rows', ~sat)):
    print(f'{nm:18s} n={sel.sum():7d}  AUC plain {roc_auc_score(lab[sel], R[sel, 1]):.4f}  filtered {roc_auc_score(lab[sel], R[sel, 2]):.4f}')
