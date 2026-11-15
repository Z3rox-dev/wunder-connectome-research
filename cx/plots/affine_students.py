"""Per regime x target affine calibration (WLS, weights |clip y| = metric weights) fitted on train-only ensembles, scored rows of all valid.
Compares parameters between label members (LE8T x8) and students (LXT/STETT/STLT x2 each, production-like recipe) and gives the 2-fold
out-of-sample gain for each. If student parameters are stable across folds, they are the candidate calibration for the RT52 package."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
m = np.asarray(VM[:])[:, 99:] > 0; si, ri = np.nonzero(m)
y = np.asarray(VY[:])[:, 99:][si, ri].astype(np.float32); rg = reg[si]
def load(fs): return sum(np.load(f'/dev/shm/q_{f}.npz')['v'][:, 99:][si, ri].astype(np.float32) for f in fs) / len(fs)
def wp(pr, sel):
    o = []
    for t in range(2):
        Y = np.clip(y[sel, t], -2, 2); P = np.clip(pr[sel, t], -2, 2); w = np.abs(Y).astype(np.float64); s = w.sum()
        my, mp = (w * Y).sum() / s, (w * P).sum() / s
        o.append((w * (Y - my) * (P - mp)).sum() / np.sqrt((w * (Y - my) ** 2).sum() * (w * (P - mp) ** 2).sum()))
    return np.mean(o)
def fit(p, sel):
    prm = np.zeros((4, 2, 2))
    for g in range(4):
        for t in range(2):
            a_ = sel & (rg == g); Y = np.clip(y[a_, t], -2, 2); w = np.abs(Y); F = np.c_[np.ones(a_.sum()), p[a_, t]]
            prm[g, t] = np.linalg.solve((F * w[:, None]).T @ F, (F * w[:, None]).T @ Y)
    return prm
def apply(p, prm):
    q = p.copy()
    for g in range(4):
        for t in range(2): q[rg == g, t] = prm[g, t, 0] + prm[g, t, 1] * p[rg == g, t]
    return q
ENS = {'T8': [f'LE8T_s{s}' for s in (300, 400, 500, 600, 700, 800, 900, 1000)],
       'STU6': ['LXT_s96', 'LXT_s197', 'STETT_s96', 'STETT_s197', 'STETTS_s96', 'STETTS_s197']}
rs = np.random.RandomState(1); perm = rs.permutation(len(reg)); H = [np.isin(si, np.sort(perm[:len(reg) // 2])), np.isin(si, np.sort(perm[len(reg) // 2:]))]
allr = np.ones(len(y), bool); P = {}
for nm, fs in ENS.items():
    p = load(fs); P[nm] = p
    prm = fit(p, allr); np.save(f'/workspace/cx/logs/affine_{nm}.npy', prm)
    print(f'{nm} base {wp(p, allr):.5f}  params (regime: t0 a,b | t1 a,b):')
    for g in range(4): print(f'   r{g}: ' + ' | '.join(f'{prm[g, t, 0]:+.3f} {prm[g, t, 1]:.3f}' for t in range(2)))
    for f in range(2):
        tr, te = H[f], H[1 - f]; pf = fit(p, tr); q = apply(p, pf); qs = apply(p, pf * np.array([0, 1])[None, None] + np.array([0, 0])[None, None])
        pf_s = pf.copy(); pf_s[..., 0] = 0; qs = apply(p, pf_s)
        print(f'   fold {f}: affine {wp(q, te) - wp(p, te):+.5f}  scale-only {wp(qs, te) - wp(p, te):+.5f}  ' + ' '.join(f'r{g} {wp(q, te & (rg == g)) - wp(p, te & (rg == g)):+.4f}' for g in range(4)), flush=True)
    pT = np.load('/workspace/cx/logs/affine_T8.npy')
    if nm != 'T8': print(f'   STU6 with T8 params: {wp(apply(p, pT), allr) - wp(p, allr):+.5f}')
