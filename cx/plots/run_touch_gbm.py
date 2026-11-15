"""Run vs touch: does any indicator add to the model? Event-level LightGBM (lag-3 indicator values from run_touch.npz), split by alternating events
is NOT safe -> rebuild with sequence ids is costly, so use the stored group order: events are stored sequence by sequence; split into contiguous
blocks of ~equal size (blocks never share a sequence boundary except at the cut) -> 2-fold by block parity (20 blocks)."""
import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
Z = np.load('/workspace/cx/plots/png/run_touch.npz'); lab = Z['lab']
names = [k[3:] for k in Z.files if k.startswith('v3|')]
X = np.stack([Z[f'v3|{n}'] for n in names], 1); n = len(lab); blk = (np.arange(n) * 20 // n) % 2
def run(cols, tag):
    q = np.zeros(n)
    for f in range(2):
        tr, te = blk != f, blk == f
        g = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=500, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1)
        g.fit(X[tr][:, cols], lab[tr]); q[te] = g.predict_proba(X[te][:, cols])[:, 1]
    print(f'{tag:40s} held-out AUC {roc_auc_score(lab, q):.4f}', flush=True); return q
im = [names.index('model max|p|'), names.index('model |p0-p1|')]
run(im, 'model outputs only')
run(list(range(len(names))), 'model + all indicators')
run([k for k in range(len(names)) if k not in im], 'indicators only (no model)')
