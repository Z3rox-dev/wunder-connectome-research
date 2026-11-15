"""Diagnose the run-vs-touch AUC gain of GBM(M+F) over GBM(M) on V2: calibration, within- vs between-sequence, per sub-market."""
import sys, numpy as np
from sklearn.metrics import roc_auc_score, log_loss
sys.path.insert(0, '/workspace/cx'); from common import D, splits
Z = np.load(sys.argv[1]); y, seq = Z['y'], Z['seq']; R = np.load(sys.argv[2])
v2 = np.isin(seq, splits()['v2']); ti = np.round(y / .657).astype(int); run = (np.maximum(ti[:, 0], ti[:, 1]) > 0)[v2]; s = seq[v2]
C = np.load(D + 'lt_cluster_valid.npy')[s]; w = np.abs(np.clip(y[v2], -2, 2)).sum(1)
qM, qF, qMF = R['run_vs_touch|M'], R['run_vs_touch|F'], R['run_vs_touch|MF']
print('mean run V2', run.mean(), 'mean pred M', qM.mean(), 'MF', qMF.mean(), 'F', qF.mean())
for nm, q in (('M', qM), ('F', qF), ('MF', qMF)):
    # recalibrated logloss: logistic refit of logit(q) on half of V2 seqs, eval on other half
    lg = np.log(q / (1 - q)); us = np.unique(s); h = np.isin(s, us[::2])
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression().fit(lg[h, None], run[h]); qq = lr.predict_proba(lg[~h, None])[:, 1]
    # within-sequence: demean by per-seq mean of prediction and compute pooled AUC of residual ranks; also mean of per-seq AUCs
    au = [roc_auc_score(run[s == u], q[s == u]) for u in us if 0 < run[s == u].mean() < 1 and (s == u).sum() > 200]
    seqm = {u: q[s == u].mean() for u in us}; dm = q - np.array([seqm[u] for u in s])
    print(f'{nm:3s} pooled AUC {roc_auc_score(run, q):.4f} | recal logloss (half V2) {log_loss(run[~h], qq):.5f} | mean per-seq AUC {np.mean(au):.4f} | demeaned pooled AUC {roc_auc_score(run, dm):.4f} | '
          + ' '.join(f'c{c} {roc_auc_score(run[C == c], q[C == c]):.4f}' for c in (0, 1, 2)))
# between-sequence: corr of per-seq mean pred vs per-seq run rate
us = np.unique(s); rr = np.array([run[s == u].mean() for u in us])
for nm, q in (('M', qM), ('MF', qMF)): print(nm, 'corr(seq mean pred, seq run rate)', np.corrcoef([q[s == u].mean() for u in us], rr)[0, 1].round(3))
