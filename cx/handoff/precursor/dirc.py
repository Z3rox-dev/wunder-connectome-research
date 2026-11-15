"""Low-variance direction corrector for r3 long waits.
dL = logit(P(up | model + group)) - logit(P(up | model only)), classifiers trained on rows with age>=G of the fit half (target = sign of next mid move).
p'_k = p_k + beta_k * dL on rows with age>=G (beta fitted on out-of-fold dL inside the fit half); eval on the other half.  argv: G group"""
import sys, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from ev import *
exec(open(OUT + 'groups.py').read())
G = int(sys.argv[1]); grp = sys.argv[2]
pc = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_data_in_leaf=3000, lambda_l2=10, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, verbose=-1, num_threads=4)
age = col('age'); gate = age >= G; seq = col('seq').astype(int); nz = d != 0
X0 = np.c_[pm, P, la]; X1 = np.c_[X0, GR[grp]]
def dl(tr, te):
    out = []
    for X in (X0, X1):
        b = lgb.train(pc, lgb.Dataset(X[tr], (d[tr] > 0).astype(float), weight=w[tr]), 200); out.append(b.predict(X[te], raw_score=True))
    return out[1] - out[0], out
res = []
for h in (1, 0):
    fh, eh = HALFV != h, HALFV == h
    # out-of-fold dL inside the fit half (2 folds by sequence) -> beta
    fold = (seq % 2 == 0); oof = np.zeros(len(R))
    for a in (0, 1):
        tr = fh & gate & nz & (fold == a); te = fh & gate & (fold != a); oof[te] = dl(tr, te)[0]
    sel = fh & gate; beta = []
    for k in range(2):
        yk = np.clip(Y[sel, k], -2, 2); ww = np.abs(yk); A = np.c_[P[sel, k], oof[sel]]
        sol = np.linalg.lstsq(A * np.sqrt(ww)[:, None], yk * np.sqrt(ww), rcond=None)[0]; beta.append(sol[1] / sol[0])   # relative to the fitted p-scale
    te = eh & gate; dle, (l0, l1) = dl(fh & gate & nz, te)
    t = TON[te]; s = f'   dir AUC h{h} (rows age>={G}, d!=0):'
    for (lo, hi), n in zip(CELLS, CN):
        c = (t >= lo) & (t < hi) & nz[te]
        if c.sum() > 1000: s += f' {n} {roc_auc_score(d[te][c] > 0, l0[c], sample_weight=w[te][c]):.4f}->{roc_auc_score(d[te][c] > 0, l1[c], sample_weight=w[te][c]):.4f}'
    print(s, ' beta', np.round(beta, 3), flush=True)
    base = P[eh]; pr = base.copy(); ge = gate[eh]
    for k in range(2): pr[ge, k] = base[ge, k] + beta[k] * dle
    res.append(report(f'dirc age>={G} {grp}', h, pr, base) - glob(h, base))
print(f'SUMMARY dirc {G} {grp}: d h1 {res[0]:+.5f} h0 {res[1]:+.5f} mean {np.mean(res):+.5f}', flush=True)
