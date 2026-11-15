"""LEAK-FREE momentum test: past event directions from the feature-only classifier (plots/event_dir.py coef, fitted on EVEN sequences),
evaluated on ODD large-tick valid sequences, rows far from the next event (>75 rows) and all scored rows."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); lt = np.load(D + 'lt_cluster_valid.npy')
P = (np.load('/dev/shm/q_T12H_s96.npz')['v'].astype(np.float32) + np.load('/dev/shm/q_T12H_s197.npz')['v'].astype(np.float32)) / 2
cf = np.load('/workspace/cx/plots/png/event_dir_coef.npy'); Wc, bc = cf[:-1], cf[-1]
rows = []
for i in np.where(lt >= 0)[0]:
    if i % 2 == 0: continue
    x = np.asarray(VX[i], np.float32); y = np.asarray(VY[i], np.float32); m = np.asarray(VM[i]).copy(); m[:99] = False
    ch = np.where(x[:, 110] < -5)[0]; ch = ch[ch >= 2]
    if len(ch) < 30: continue
    Fe = np.c_[x[ch, 0:44] - x[ch - 1, 0:44], x[ch, 0:44], x[ch - 1, 0:44]]; edir = np.sign(Fe @ Wc + bc)     # causal: only rows ch, ch-1
    cs = np.r_[0, np.cumsum(edir)]; idx = np.arange(L); j = np.searchsorted(ch, idx, side='right')
    nxt = np.where(j < len(ch), ch[np.minimum(j, len(ch) - 1)] - idx, 99999)
    k = m & (j >= 25) & (j < len(ch))
    fam = np.sign(y[:, 0] - y[:, 1]); w = np.abs(np.clip(y, -2, 2)).sum(1)
    rows.append(np.c_[np.stack([cs[j] - cs[np.maximum(j - n, 0)] for n in (1, 3, 10, 25)], 1)[k], (P[i][:, 0] - P[i][:, 1])[k], fam[k], w[k], nxt[k]])
A = np.concatenate(rows); A = A[A[:, 5] != 0]
for tag, sel in (('far rows (next change > 75 rows)', A[:, 7] > 75), ('all scored rows', np.ones(len(A), bool))):
    B = A[sel]; lab = B[:, 5] > 0; w = B[:, 6]
    print(f'{tag}: n {len(B)} | model AUC {roc_auc_score(lab, B[:, 4], sample_weight=w):.4f} | ' + ' '.join(f'last{n} {roc_auc_score(lab, B[:, c], sample_weight=w):.4f}' for c, n in enumerate((1, 3, 10, 25))))
    half = np.arange(len(B)) % 2 == 0
    for t2, cols in (('model only', [4]), ('model + past directions', [0, 1, 2, 3, 4])):
        lr = LogisticRegression(max_iter=500).fit(B[half][:, cols], lab[half], sample_weight=w[half]); print(f'     {t2}: holdout AUC {roc_auc_score(lab[~half], lr.decision_function(B[~half][:, cols]), sample_weight=w[~half]):.4f}')
