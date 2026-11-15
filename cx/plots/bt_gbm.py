"""Large-tick hidden-information probe, step 2: LightGBM on V1 -> evaluate V2 (sequence split), three input sets:
  M  = cached train-only model prediction (avg LE8T s300..600: p0, p1)
  F  = engineered causal features (plots/bt_feats.py)
  MF = both.
Targets on scored rows: run vs touch, direction (up vs down), run size k (among runs), and the metric readout
(regression of clip(y_t) with weight |clip(y_t)| = E[|y|y]/E[|y|]) scored with the |y|-weighted Pearson on V2 large tick and globally."""
import sys, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss
sys.path.insert(0, '/workspace/cx'); from common import D, splits
Z = np.load(sys.argv[1]); F, y, seq, row, p = Z['F'], Z['y'], Z['seq'], Z['row'], Z['p']
NT = 16
sp = splits(); v1 = np.isin(seq, sp['v1']); v2 = np.isin(seq, sp['v2'])
r = np.random.RandomState(0); v1s = np.unique(seq[v1]); es_seqs = r.choice(v1s, len(v1s) // 5, replace=False)
es = np.isin(seq, es_seqs); fit = v1 & ~es
yc = np.clip(y, -2, 2); ti = np.round(y / .657).astype(int)
run = np.maximum(ti[:, 0], ti[:, 1]) > 0; up = ti[:, 0] > ti[:, 1]; k = np.maximum(ti[:, 0], ti[:, 1])
w = np.abs(yc).sum(1)
print('rows', len(y), 'V1', v1.sum(), 'V2', v2.sum(), flush=True)
print(f'run share {run.mean():.3f} (metric-weight share {w[run].sum() / w.sum():.3f}), up share {up.mean():.3f}; k|run:',
      {kk: round(float((k[run] == kk).mean()), 3) for kk in range(1, 7)}, flush=True)
from collections import Counter; print('top (t0,t1):', Counter(map(tuple, ti[v2])).most_common(8), flush=True)
P = np.c_[p, p[:, 0] - p[:, 1], p.sum(1), p.max(1)]
SETS = {'M': P, 'F': F, 'MF': np.c_[P, F]}
def wauc(lab, s, ww): return roc_auc_score(lab, s, sample_weight=ww)
def gbm(X, t, mask_fit, mask_es, obj='binary', wt=None, ncls=None, lr=.05, leaves=63):
    prm = dict(objective=obj, learning_rate=lr, num_leaves=leaves, min_data_in_leaf=500, feature_fraction=.5, bagging_fraction=.7, bagging_freq=1,
               lambda_l2=10, verbose=-1, num_threads=NT, max_bin=63)
    if ncls: prm['num_class'] = ncls
    dt = lgb.Dataset(X[mask_fit], t[mask_fit], weight=None if wt is None else wt[mask_fit], free_raw_data=True)
    dv = lgb.Dataset(X[mask_es], t[mask_es], weight=None if wt is None else wt[mask_es], reference=dt)
    return lgb.train(prm, dt, 3000, valid_sets=[dv], callbacks=[lgb.early_stopping(100, verbose=False)])
res = {}
# ---- run vs touch, direction
for task, lab, sel in (('run_vs_touch', run, np.ones(len(y), bool)), ('direction', up, np.ones(len(y), bool))):
    print(f'== {task}', flush=True)
    raw = {'run_vs_touch': P[:, 4], 'direction': P[:, 2]}[task]
    s2 = v2 & sel
    print(f'   raw model score ({"max(p0,p1)" if task == "run_vs_touch" else "p0-p1"}): AUC {roc_auc_score(lab[s2], raw[s2]):.4f}  wAUC {wauc(lab[s2], raw[s2], w[s2]):.4f}', flush=True)
    for nm, X in SETS.items():
        b = gbm(X, lab.astype(float), fit & sel, es & sel)
        q = b.predict(X[s2]); res[(task, nm)] = q
        print(f'   {nm:3s} trees {b.best_iteration:4d}  AUC {roc_auc_score(lab[s2], q):.4f}  wAUC {wauc(lab[s2], q, w[s2]):.4f}  logloss {log_loss(lab[s2], np.clip(q, 1e-6, 1 - 1e-6)):.5f}', flush=True)
        if nm == 'F' or nm == 'MF':
            imp = b.feature_importance('gain'); o = np.argsort(-imp)[:25]
            print(f'   {nm} top gain cols:', ', '.join(f'{j}:{imp[j] / imp.sum():.3f}' for j in o), flush=True)
    # run vs touch split by predicted direction confidence regimes: AUC within up-runs vs touch-up etc.
# ---- k among runs (multiclass 1,2,3,4+)
print('== run size k (among runs)', flush=True)
kc = np.clip(k, 1, 4) - 1; s2 = v2 & run
for nm, X in SETS.items():
    b = gbm(X, kc.astype(float), fit & run, es & run, obj='multiclass', ncls=4)
    q = b.predict(X[s2]); ek = (q * np.arange(1, 5)).sum(1)
    from scipy.stats import spearmanr
    print(f'   {nm:3s} trees {b.best_iteration:4d}  mlogloss {log_loss(kc[s2], q, labels=[0, 1, 2, 3]):.5f}  acc {(q.argmax(1) == kc[s2]).mean():.4f}  spearman(E[k],k) {spearmanr(ek, kc[s2])[0]:.4f}', flush=True)
prior = np.bincount(kc[fit & run], minlength=4) / (fit & run).sum(); print('   prior mlogloss', round(log_loss(kc[s2], np.tile(prior, (s2.sum(), 1)), labels=[0, 1, 2, 3]), 5), flush=True)
np.savez(sys.argv[2], **{f'{a}|{b}': v for (a, b), v in res.items()})
