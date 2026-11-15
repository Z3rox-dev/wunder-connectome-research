import numpy as np, sys
sys.path.insert(0, '.'); from build import RN
from sklearn.metrics import roc_auc_score
R = np.load('rows.npy', mmap_mode='r'); c = {n: np.asarray(R[:, k]) for k, n in enumerate(RN)}
UN = np.array([.125, .241, .469, .657]); u = UN[c['reg'].astype(int)]
W = .5 * (np.abs(np.clip(c['y0'] * u, -2, 2)) + np.abs(np.clip(c['y1'] * u, -2, 2)))
dn = np.sign(c['nb'] + c['na']); dl = np.sign(c['y0'] - c['y1']); pm = c['p0'] - c['p1']
for g in range(4):
    s = (c['reg'] == g) & (c['tonext'] < 99999)
    ok = (dn[s] == dl[s]); nz = dn[s] != 0
    print(f'reg {g}: weighted agreement sign(next mid move)==sign(t0-t1): {(W[s] * ok).sum() / W[s].sum():.3f} (next move nonzero {(W[s]*nz).sum()/W[s].sum():.3f})',
          f'| model AUC for label dir {roc_auc_score(dl[s] > 0, pm[s], sample_weight=W[s]):.3f}, for next-move dir {roc_auc_score(dn[s][nz] > 0, pm[s][nz], sample_weight=W[s][nz]):.3f}')
    # by tonext bucket
    for lo, hi in ((0, 5), (5, 20), (20, 100), (100, 500), (500, 99999)):
        b = s & (c['tonext'] >= lo) & (c['tonext'] < hi) & (dn != 0)
        if b.sum() > 1000: print(f'    tonext {lo}-{hi}: w {W[b].sum() / W[s].sum():.3f}  model AUC next-dir {roc_auc_score(dn[b] > 0, pm[b], sample_weight=W[b]):.3f}  agree {(W[b]*(dn[b]==dl[b])).sum()/W[b].sum():.3f}')
