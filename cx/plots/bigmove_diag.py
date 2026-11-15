"""Large tick, scored valid rows: how well does UT10_s96 separate price moves (UP/DOWN) from queue outcomes (A/B) given the side,
and how does that depend on time since the last quote change and on the best-queue sizes (decoded comps)?"""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import *
from sklearn.metrics import roc_auc_score
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); UV = np.load(D + 'valid_unit.npy')
P = np.load('/dev/shm/q_UT10_s96.npz')['v']; big = np.flatnonzero(np.abs(UV - 0.657) < 0.03)
R = []
for g in big:
    m = np.asarray(VM[g]).copy(); m[:99] = False
    if not m.any(): continue
    x = np.asarray(VX[g], dtype=np.float32); y = np.round(np.asarray(VY[g]) / 0.657).astype(int); p = P[g].astype(np.float32)
    ev = x[:, 110] < -5; last = np.maximum.accumulate(np.where(ev, np.arange(L), -10 ** 6)); since = np.arange(L) - last
    cls = np.select([(y[:, 0] == 0) & (y[:, 1] == -1), (y[:, 0] == -1) & (y[:, 1] == 0), y[:, 0] <= -3, y[:, 1] <= -3], [0, 1, 2, 3], 4)  # A, B, DOWN(-3,+k), UP(+k,-3)
    R.append(np.c_[cls[m], p[m, 0], p[m, 1], since[m], x[m, 22:44]])
R = np.concatenate(R); cls = R[:, 0].astype(int)
print('class shares A/B/DOWN/UP/other:', np.round(np.bincount(cls, minlength=5) / len(cls), 3))
# side known: bid family = A or UP (t0 >= t1); within it, UP vs A from the t0 prediction; ask family = B or DOWN, DOWN vs B from t1
for nm, pos, neg, col in (('bid side: UP vs A', 3, 0, 1), ('ask side: DOWN vs B', 2, 1, 2)):
    k = (cls == pos) | (cls == neg); lab = cls[k] == pos
    print(f'{nm:22s} n={k.sum():7d}  AUC {roc_auc_score(lab, R[k, col]):.3f}   (share of moves {lab.mean():.2f})')
    for lo, hi in ((0, 3), (3, 21), (21, 201), (201, 10 ** 9)):
        kk = k & (R[:, 3] >= lo) & (R[:, 3] < hi)
        if kk.sum() > 500: print(f'   rows since change {lo:>3}-{hi if hi < 10**9 else "inf":>4}: n={kk.sum():7d} AUC {roc_auc_score(cls[kk] == pos, R[kk, col]):.3f}  move share {(cls[kk] == pos).mean():.2f}')
