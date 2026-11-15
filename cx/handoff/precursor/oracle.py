"""Step 1: the decisive future of r3 long waits + information upper bound of next-event knowledge (cross-fitted V1<->V2)."""
import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from ev import *
w = 0.5 * (np.abs(np.clip(Y[:, 0], -2, 2)) + np.abs(np.clip(Y[:, 1], -2, 2)))
nb, na, tre, sp, nsp = col('nb'), col('na'), col('tre'), col('sp'), col('nsp')
yt0, yt1 = col('yt0'), col('yt1'); d = np.sign(nb + na); touch = (yt0 + yt1) == -sp; ldir = np.sign(yt0 - yt1)
pm = P[:, 0] - P[:, 1]
print('total r3 scored rows', len(R), ' weight share by cell:', [f'{n} {w[(TON >= lo) & (TON < hi)].sum() / w.sum():.3f}' for (lo, hi), n in zip(CELLS, CN)])
for (lo, hi), n in zip(CELLS, CN):
    c = (TON >= lo) & (TON < hi) & (TON < 99999); W = w[c].sum()
    tr = {}
    for a, b in ((0, 1), (-1, 0), (1, 1), (-1, -1), (1, 0), (0, -1), (0, 2), (-2, 0)):
        tr[(a, b)] = w[c & (nb == a) & (na == b)].sum() / W
    oth = 1 - sum(tr.values())
    print(f'\ncell {n}: transitions (dbid,dask) weight: ' + ' '.join(f'{k}:{v:.3f}' for k, v in tr.items() if v > .003) + f' other {oth:.3f}')
    print(f'   trade at next event {w[c & (tre > 0)].sum() / W:.3f} | spread after next event 2+: {w[c & (nsp >= 2)].sum() / W:.3f} | touch rows {w[c & touch].sum() / W:.3f}'
          f' | label dir == next dir {w[c & (ldir == d)].sum() / W:.3f}')
    nz = c & (d != 0)
    print(f'   model AUC next dir {roc_auc_score(d[nz] > 0, pm[nz], sample_weight=w[nz]):.3f}  | P(up) {w[nz & (d > 0)].sum() / w[nz].sum():.3f}'
          f' | AUC dir among trade-events {roc_auc_score(d[nz & (tre > 0)] > 0, pm[nz & (tre > 0)], sample_weight=w[nz & (tre > 0)]):.3f} cancel-events {roc_auc_score(d[nz & (tre == 0)] > 0, pm[nz & (tre == 0)], sample_weight=w[nz & (tre == 0)]):.3f}')
    for nm, sel in (('touch', touch), ('run', ~touch)):
        cc = c & sel; print(f'   {nm}: weight {w[cc].sum() / W:.3f} model corr {wc2(Y, P, cc):.3f}  label |t| mean-ticks y0 {np.average(np.abs(yt0[cc]), weights=w[cc]):.2f}')
# ---- oracle: LightGBM on [p, oracle features], fit on one half, eval other
lt = np.log1p(np.minimum(TON, 20000))
OR = {'dir': np.c_[d], 'type(no dir)': np.c_[tre, np.abs(nb) + np.abs(na), nsp, lt], 'tonext only': np.c_[lt],
      'dir+type': np.c_[d, nb, na, tre, nsp, lt], 'dir+type+run': np.c_[d, nb, na, tre, nsp, lt, touch]}
prm = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, lambda_l2=1, verbose=-1, num_threads=4)
for h in (1, 0):
    f, e = HALFV != h, HALFV == h; base = P[e]; report('ens8 raw', h, base)
    for nm, Z in [('p only', np.zeros((len(R), 0)))] + list(OR.items()):
        X = np.c_[P, col('age'), Z]; pr = np.zeros((e.sum(), 2))
        for k in range(2):
            yk = np.clip(Y[f, k], -2, 2); bst = lgb.train(prm, lgb.Dataset(X[f], yk, weight=np.abs(yk)), 300); pr[:, k] = bst.predict(X[e])
        report('oracle ' + nm, h, pr, base)
        # restricted: oracle only applied in long waits (tonext>=20), else p-only model
        if nm == 'p only': pp = pr.copy()
        else:
            q = pp.copy(); lw = TON[e] >= 20; q[lw] = pr[lw]; report('   ...only in waits>=20', h, q, base)
