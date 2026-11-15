"""Causal state-aware corrections on the large tick, fitted on one validation half and tested on the other (V1<->V2).
Global WP recomputed with all regimes (small ticks untouched). Model = forensic_base (8 LE8T train-only)."""
import numpy as np, sys, os
os.chdir('/workspace/cx/eda2/f4_prevedibilita'); sys.path.insert(0, '.')
from common_f4 import load_valid, add_derived, wp, wp1
call = add_derived(load_valid()); os.chdir('/workspace/cx/eda2/f6_stati')
big = call['reg'] == 3
c = dict(np.load('rows_big.npz')); F1 = np.load('i1feat_big.npy')
assert (c['row'] == call['row'][big]).all()
u = .657; y0, y1 = c['y0'] * u, c['y1'] * u; p0, p1 = c['p0'].astype(np.float64), c['p1'].astype(np.float64); st = c['st']; half = c['half']
S = np.stack([st == s for s in (-1, 0, 1, 2)], 1).astype(np.float64)
age = F1[:, 22]; gates = np.stack([age <= 10, (age > 10) & (age <= 100), age > 100], 1).astype(np.float64)
i1f = np.concatenate([F1[:, :22] * g[:, None] for g in gates.T], 1)
base_f = np.c_[c['imb'], c['lastdir'], np.clip(c['mom10'], -5, 5), np.log1p(c['age']), c['spread'] > 1, np.log1p(c['i1act']), np.log1p(F1[:, 23])]
def design(kind, p, ix):
    S_, bf, i1 = S[ix], base_f[ix], i1f[ix]
    one = np.ones((len(p), 1))
    if kind == 'scala per stato': return np.c_[one, S_ * p[:, None]]
    if kind == 'scala x segnali (no intercette)': return np.c_[one, S_ * p[:, None], np.concatenate([S_ * (bf[:, [k]] - bf[:, [k]].mean()) for k in range(bf.shape[1])], 1)]
    if kind == '+ i1 (no intercette)': return np.c_[one, S_ * p[:, None], np.concatenate([S_ * (bf[:, [k]] - bf[:, [k]].mean()) for k in range(bf.shape[1])], 1), i1, S_[:, [2]] * i1]
    if kind == 'affine': return np.c_[S_, S_ * p[:, None]]
    if kind == 'stato x segnali': return np.c_[S_, S_ * p[:, None], np.concatenate([S_ * bf[:, [k]] for k in range(bf.shape[1])], 1)]
    if kind == '+ i1 ultimo cambio': return np.c_[S_, S_ * p[:, None], np.concatenate([S_ * bf[:, [k]] for k in range(bf.shape[1])], 1), i1, S_[:, [2]] * i1]
def fitpred(Xa, ya, wa, Xb, lam=1.0):
    A = (Xa * wa[:, None]).T @ Xa + lam * np.eye(Xa.shape[1]); b = (Xa * wa[:, None]).T @ ya
    return Xb @ np.linalg.solve(A, b)
def glob(q0, q1):
    P0 = call['p0'].astype(np.float64).copy(); P1 = call['p1'].astype(np.float64).copy(); P0[big] = q0; P1[big] = q1
    return wp(call, P0, P1)
g0 = glob(p0, p1); print(f'base: globale {g0:.5f}  tick grande {0.5 * (wp1(y0, p0) + wp1(y1, p1)):.5f}')
for kind in ('scala per stato', 'scala x segnali (no intercette)', '+ i1 (no intercette)', 'affine'):
    q0, q1 = p0.copy(), p1.copy()
    for h in (0, 1):
        a, b = half != h, half == h
        for yy, pp, qq in ((y0, p0, q0), (y1, p1, q1)):
            Xa, Xb = design(kind, pp[a], a), design(kind, pp[b], b); w = np.abs(np.clip(yy[a], -2, 2))
            qq[b] = fitpred(Xa, np.clip(yy[a], -2, 2), w, Xb)
    gg = glob(q0, q1)
    cells = '  '.join(f'st{s} {0.5 * (wp1(y0[st == s], q0[st == s]) + wp1(y1[st == s], q1[st == s])) - 0.5 * (wp1(y0[st == s], p0[st == s]) + wp1(y1[st == s], p1[st == s])):+.4f}' for s in (-1, 0, 1, 2))
    cl = '  '.join(f'seq c{k} {0.5 * (wp1(y0[c["cl"] == k], q0[c["cl"] == k]) + wp1(y1[c["cl"] == k], q1[c["cl"] == k])) - 0.5 * (wp1(y0[c["cl"] == k], p0[c["cl"] == k]) + wp1(y1[c["cl"] == k], p1[c["cl"] == k])):+.4f}' for k in range(3))
    hh = '  '.join(f'metà{h} {0.5 * (wp1(y0[half == h], q0[half == h]) + wp1(y1[half == h], q1[half == h])) - 0.5 * (wp1(y0[half == h], p0[half == h]) + wp1(y1[half == h], p1[half == h])):+.4f}' for h in (0, 1))
    print(f'{kind:22s} globale {gg - g0:+.5f} | tick grande {0.5 * (wp1(y0, q0) + wp1(y1, q1)) - 0.5 * (wp1(y0, p0) + wp1(y1, p1)):+.5f} | {cells} | {cl} | {hh}', flush=True)
