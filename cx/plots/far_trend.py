"""Far-from-event large-tick rows (next i0 quote change > 75 rows away): does the history of PAST move directions (momentum / mean reversion
at the event level) predict the next move beyond the model? Past event direction = sign(t0-t1) just before each past quote change (diagnostic)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.metrics import roc_auc_score
VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); lt = np.load(D + 'lt_cluster_valid.npy')
P = (np.load('/dev/shm/q_T12H_s96.npz')['v'].astype(np.float32) + np.load('/dev/shm/q_T12H_s197.npz')['v'].astype(np.float32)) / 2
rows = []
for i in np.where(lt >= 0)[0]:
    x = np.asarray(VX[i], np.float32); y = np.asarray(VY[i], np.float32); m = np.asarray(VM[i]).copy(); m[:99] = False
    ch = np.where(x[:, 110] < -5)[0]
    if len(ch) < 30: continue
    edir = np.sign(y[np.maximum(ch - 1, 0), 0] - y[np.maximum(ch - 1, 0), 1])        # direction of each quote change
    cs = np.r_[0, np.cumsum(edir)]
    idx = np.arange(L); j = np.searchsorted(ch, idx, side='right')            # number of past changes at row t
    nxt = np.where(j < len(ch), ch[np.minimum(j, len(ch) - 1)] - idx, 99999)
    k = m & (nxt > 75) & (j >= 25) & (j < len(ch))
    if not k.any(): continue
    feats = [cs[j] - cs[np.maximum(j - n, 0)] for n in (1, 3, 10, 25)]
    fam = np.sign(y[:, 0] - y[:, 1]); w = np.abs(np.clip(y, -2, 2)).sum(1)
    rows.append(np.c_[np.stack(feats, 1)[k], (P[i][:, 0] - P[i][:, 1])[k], fam[k], w[k]])
A = np.concatenate(rows); ok = A[:, 5] != 0; A = A[ok]; lab = A[:, 5] > 0; w = A[:, 6]
print('far rows', len(A), 'UP share', lab.mean().round(3))
print('model p0-p1 AUC', round(roc_auc_score(lab, A[:, 4], sample_weight=w), 4))
for c, n in enumerate((1, 3, 10, 25)):
    a = roc_auc_score(lab, A[:, c], sample_weight=w); print(f'sum of last {n:2d} move directions: AUC {a:.4f} ({"momentum" if a > 0.5 else "mean reversion"})')
from sklearn.linear_model import LogisticRegression
half = np.arange(len(A)) % 2 == 0
for tag, cols in (('model only', [4]), ('model + past directions', [0, 1, 2, 3, 4])):
    lr = LogisticRegression(max_iter=500).fit(A[half][:, cols], lab[half], sample_weight=w[half]); print(f'{tag}: holdout AUC {roc_auc_score(lab[~half], lr.decision_function(A[~half][:, cols]), sample_weight=w[~half]):.4f}')
