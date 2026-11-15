"""Non-parametric lookup test. Discrete state cell = (regime, spread, last move dir, last spread change, imbalance q5, bb q4, ba q4, age bucket, mom10 sign).
(a) pure table E_train[y|cell] (3500 train seqs, rows weighted by P(scored)) scored on valid vs the model;
(b) cell corrections of the model: residual mean E[y-p|cell] estimated on one valid half (or train-table minus model mean), applied with shrinkage to the other half."""
import numpy as np
from common_f4 import *
c = add_derived(load_valid()); u = c['unit']; reg = c['reg'].astype(int); half = c['half']
T = np.load('state_train.npy'); t = {n: T[:, k] for k, n in enumerate(NAMES)}; t = add_derived(t); t['unit'] = UNITS[t['reg'].astype(int)]
print('train rows', len(T), 'valid rows', len(c['y0']))
# bucket edges from train per regime
def cells(d, E):
    g = d['reg'].astype(int); key = g.astype(np.int64)
    sp = np.clip(d['spread'], 1, 4).astype(np.int64) - 1
    key = key * 4 + sp
    key = key * 3 + (d['lastdir'].astype(np.int64) + 1)
    key = key * 3 + (d['lastsp'].astype(np.int64) + 1)
    for f, nb in (('imb', 5), ('bb', 4), ('ba', 4)):
        b = np.zeros(len(g), np.int64)
        for r in range(4):
            s = g == r; b[s] = np.digitize(d[f][s], E[(f, r)])
        key = key * nb + b
    key = key * 6 + np.digitize(d['age'], [1, 11, 61, 201, 1001])
    key = key * 3 + (np.sign(np.round(d['mom10'])).astype(np.int64) + 1)
    return key
E = {}
for f, nb in (('imb', 5), ('bb', 4), ('ba', 4)):
    for r in range(4):
        s = t['reg'] == r; E[(f, r)] = np.quantile(t[f][s], np.linspace(0, 1, nb + 1)[1:-1])
kt, kv = cells(t, E), cells(c, E)
uk, inv = np.unique(np.r_[kt, kv], return_inverse=True); it, iv = inv[:len(kt)], inv[len(kt):]; K = len(uk)
print('cells used', K, 'train cells', len(np.unique(it)), 'valid cells', len(np.unique(iv)))
P = [c['p0'], c['p1']]; Yv = [c['y0'] * u, c['y1'] * u]; Yt = [t['y0'] * t['unit'], t['y1'] * t['unit']]
wt = t['w']
# (a) pure table
tab = []; nt = np.bincount(it, wt, K)
for j in range(2):
    m = np.bincount(it, np.clip(Yt[j], -2, 2) * wt, K) / np.maximum(nt, 1e-9)
    # fallback: regime mean
    for r in range(4):
        s = t['reg'] == r; rm = (np.clip(Yt[j][s], -2, 2) * wt[s]).sum() / wt[s].sum()
        sel = (nt < 5) & np.isin(np.arange(K), np.unique(iv[reg == r])); m[sel] = rm
    tab.append(m[iv])
print('(a) pure train table on valid: global', round(wp(c, tab[0], tab[1]), 4), ' per regime', [round(wp(c, tab[0], tab[1], reg == r), 4) for r in range(4)])
print('    model                       : global', round(wp(c, P[0], P[1]), 4), ' per regime', [round(wp(c, P[0], P[1], reg == r), 4) for r in range(4)])
print('    corr(table, model) per regime', [round(np.corrcoef(tab[0][reg == r], P[0][reg == r])[0, 1], 3) for r in range(4)])
# (b) residual corrections, cross-fit by valid half
for n0 in (200, 1000, 5000):
    out = []
    for mode in ('valid', 'train'):
        Q = [P[0].copy(), P[1].copy()]
        for h in range(2):
            A = half != h; B = half == h
            for j in range(2):
                y = np.clip(Yv[j], -2, 2); w = np.abs(y)   # metric weights
                nA = np.bincount(iv[A], None, K)
                if mode == 'valid':
                    rA = np.bincount(iv[A], (y - P[j])[A] * w[A], K) / np.maximum(np.bincount(iv[A], w[A], K), 1e-9)
                    nn = nA
                else:
                    mt = np.bincount(it, np.clip(Yt[j], -2, 2) * wt * np.abs(np.clip(Yt[j], -2, 2)), K) / np.maximum(np.bincount(it, wt * np.abs(np.clip(Yt[j], -2, 2)), K), 1e-9)
                    mp = np.bincount(iv[A], P[j][A] * w[A], K) / np.maximum(np.bincount(iv[A], w[A], K), 1e-9)
                    rA = mt - mp; nn = np.minimum(nA, nt)
                    # remove regime-level offset (period shift) so only within-regime structure is tested
                    for r in range(4):
                        cr = np.unique(iv[A & (reg == r)]); ww = nn[cr]; rA[cr] -= (rA[cr] * ww).sum() / max(ww.sum(), 1)
                shrink = nn / (nn + n0)
                Q[j][B] = P[j][B] + (shrink * rA)[iv[B]]
        g = wp(c, Q[0], Q[1]) - wp(c, P[0], P[1])
        out.append(f'{mode}: global {g:+.5f} per regime ' + ' '.join(f'{wp(c, Q[0], Q[1], reg == r) - wp(c, P[0], P[1], reg == r):+.4f}' for r in range(4)))
    print(f'(b) n0={n0}: ' + ' || '.join(out), flush=True)
# (c) which cells look biggest: on V1 residual z-score, check same sign on V2
y = np.clip(Yv[0], -2, 2) - P[0] + 0; 
for j in range(2):
    y = np.clip(Yv[j], -2, 2); w = np.abs(y); rr = (y - P[j])
    st = []
    for h in range(2):
        s = half == h
        sw = np.bincount(iv[s], w[s], K); m = np.bincount(iv[s], rr[s] * w[s], K) / np.maximum(sw, 1e-9)
        v = np.bincount(iv[s], (rr[s] ** 2) * w[s], K) / np.maximum(sw, 1e-9) - m ** 2
        n = np.bincount(iv[s], None, K); st.append((m, np.sqrt(np.maximum(v, 1e-9) / np.maximum(n, 1)), sw))
    (m1, s1, w1), (m2, s2, w2) = st
    big = (np.abs(m1 / s1) > 4) & (w1 > 0)
    agree = np.corrcoef(m1[big], m2[big])[0, 1] if big.sum() > 3 else np.nan
    print(f't{j}: cells |z|>4 on V1: {big.sum()} weight share {w1[big].sum() / w1.sum():.3f}; corr of residual means V1 vs V2 on them {agree:.3f}; same sign {(np.sign(m1[big]) == np.sign(m2[big])).mean():.3f}')
    allc = (w1 > 50) & (w2 > 50); print(f'    all cells with weight: corr residual V1 vs V2 {np.corrcoef(m1[allc], m2[allc])[0, 1]:.3f} (n {allc.sum()})')
