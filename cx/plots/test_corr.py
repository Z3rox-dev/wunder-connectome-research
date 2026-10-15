import numpy as np
from scipy.stats import spearmanr
D = '/workspace/cx/data/'
X = np.load(D + 'train_x.npy', mmap_mode='r'); Y = np.load(D + 'train_y.npy', mmap_mode='r')
rng = np.random.default_rng(0); seqs = np.sort(rng.choice(len(X), 400, replace=False))
def roll(a, W):                     # trailing sums over the last W rows (past only)
    c = np.cumsum(np.r_[0.0, a]); return c[W:] - c[:-W]
def rcorr(a, b, W):
    sa, sb, saa, sbb, sab = roll(a, W), roll(b, W), roll(a * a, W), roll(b * b, W), roll(a * b, W)
    va, vb = saa - sa * sa / W, sbb - sb * sb / W
    cov = sab - sa * sb / W
    ok = (va > 1e-6) & (vb > 1e-6)
    return np.where(ok, cov / np.sqrt(np.where(ok, va * vb, 1)), np.nan), np.sqrt(np.maximum(va, 0) / W), np.sqrt(np.maximum(vb, 0) / W)
for W in (50, 200):
    C, SA, SB, T = [], [], [], []
    for g in seqs:
        x = np.asarray(X[g][:, [0, 16]], dtype=np.float64); y = np.abs(np.clip(np.asarray(Y[g][:, 0]), -2, 2))
        c, sa, sb = rcorr(x[:, 0], x[:, 1], W)
        sl = slice(0, None, 10)
        C.append(c[sl]); SA.append(sa[sl]); SB.append(sb[sl]); T.append(y[W - 1:][sl])
    C, SA, SB, T = map(np.concatenate, (C, SA, SB, T)); act = SA + SB
    flat = np.isnan(C)
    print(f'\n=== finestra {W} step, {len(C)} punti ===')
    print(f'book fermo nella finestra (corr non definita): {flat.mean():.1%} dei punti, |t0| medio {T[flat].mean():.3f};  resto: |t0| medio {T[~flat].mean():.3f}')
    c, t, a = C[~flat], T[~flat], act[~flat]
    print(f'corr media tra le due colonne: {c.mean():+.3f}  (mediana {np.median(c):+.3f})')
    print(f'Spearman  corr_mobile vs |t0|: {spearmanr(c, t)[0]:+.3f}    |corr_mobile| vs |t0|: {spearmanr(np.abs(c), t)[0]:+.3f}    attivita (std mobile) vs |t0|: {spearmanr(a, t)[0]:+.3f}')
    q = np.quantile(c, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, c, side='right') - 1, 0, 9)
    print('decile corr  range             |t0| medio   frac |t0|>1')
    for i in range(10): m = b == i; print(f'   {i + 1:2d}      [{q[i]:+.2f}, {q[i + 1]:+.2f}]    {t[m].mean():.3f}       {np.mean(t[m] > 1):.3f}')
    qa = np.quantile(a, [0, .2, .4, .6, .8, 1]); ba = np.clip(np.searchsorted(qa, a, side='right') - 1, 0, 4)
    print('a parita di attivita: |t0| medio per terzile di correlazione (basso=molto anticorrelate ... alto=correlazione persa/positiva)')
    for i in range(5):
        m = ba == i; qc = np.quantile(c[m], [1 / 3, 2 / 3]); bc = np.searchsorted(qc, c[m])
        print(f'  attivita quintile {i + 1}: ' + '   '.join(f'{t[m][bc == k].mean():.3f}' for k in range(3)) + f'    (spearman interno {spearmanr(c[m], t[m])[0]:+.3f})')
