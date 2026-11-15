"""Can the per-sequence amplitude of the prediction be predicted CAUSALLY from the first 500 rows? Target a_i = weighted LS scale of the ETT teacher vs labels on TRAIN sequences
(rows >= 500). Features: simple statistics of the first 500 rows (activity rates, spread of columns) + mean |prediction| over rows 99-500 + regime. Ridge/GBM -> a_hat, applied from row 500
to STETT predictions on ALL valid (pseudo-future). python plots/seq_scale_pred.py"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.ensemble import GradientBoostingRegressor
X, Y = load('train'); T = np.load('/dev/shm/train_tchETT.npy', mmap_mode='r'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); U = np.load(D + 'train_unit.npy')
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); UV = np.load(D + 'valid_unit.npy')
R = np.arange(L)
def feats(x, p, u):
    x = np.asarray(x[:500], np.float32); d = np.abs(np.diff(x, axis=0)); ev = (x[:, 110] < -5).mean()
    return np.r_[u, ev, (d > 1e-6).mean(0)[:104].mean(), d.mean(0)[:104].mean(), x[:, :104].std(0).mean(), np.abs(p[99:500]).mean(0), np.abs(p[99:500]).std(0), (p[99:500] ** 2).mean(0)]
rs = np.random.RandomState(0); tid = rs.choice(len(U), 4000, replace=False); F, A = [], []
for i in tid:
    y = np.clip(np.asarray(Y[i], np.float32), -2, 2)[500:]; p = np.asarray(T[i], np.float32)[500:]; m = np.asarray(PM[i], np.float32)[500:]
    ww = np.abs(y) * m[:, None]; a = (ww * y * p).sum(0) / ((ww * p * p).sum(0) + 1e-9)
    F.append(feats(X[i], np.asarray(T[i], np.float32), U[i])); A.append(np.clip(a.mean(), 0.3, 3))
F, A = np.array(F), np.array(A); print('target scale a_i: pct10/50/90', np.percentile(A, [10, 50, 90]).round(3))
gb = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.7, random_state=0).fit(F[:3000], A[:3000])
print('holdout R2 of scale prediction (train seqs 3000-4000): %.3f' % (1 - ((gb.predict(F[3000:]) - A[3000:]) ** 2).sum() / ((A[3000:] - A[3000:].mean()) ** 2).sum()))
gb.fit(F, A)
S = sum(np.load(f'/dev/shm/q_STETT_s{s}.npz')['v'].astype(np.float32) for s in (96, 197, 300, 400)) / 4
sys.argv = sys.argv[:1]; exec(open('/workspace/cx/plots/v2abs.py').read().split('G = [v2]')[0])
FV = np.array([feats(VX[i], S[i], UV[i]) for i in range(len(UV))]); ah = gb.predict(FV)
for lam in (0.0, 0.5, 1.0):
    Q = S.copy()
    for i in range(len(UV)): Q[i, 500:] = S[i, 500:] * (1 + lam * (ah[i] - 1))
    allv = np.arange(len(UV)); print(f'lam {lam}: all {wp(allv, Q):.4f} | ' + ' '.join(f'r{k} {wp(allv[reg == k], Q):.4f}' for k in range(4)), flush=True)
