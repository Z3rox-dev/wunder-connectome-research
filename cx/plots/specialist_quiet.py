"""Specialist only for large-tick quiet rows (>50 rows since last quote change): GBM fitted on V1 on top of the main model
(main prediction + decoded book features), applied on V2 to those rows only; global V2 score before/after."""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import *
from scipy.signal import lfilter
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); UV = np.load(D + 'valid_unit.npy'); P = np.load('/dev/shm/v_BG6_tcn256.npy', mmap_mode='r'); sp = splits()
um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44))])
def rows(g):
    m = np.asarray(VM[g]).copy(); m[:99] = False; x = np.asarray(VX[g], dtype=np.float32); ev = x[:, 110] < -5
    last = np.maximum.accumulate(np.where(ev, np.arange(L), -10 ** 6)); q = m & ((np.arange(L) - last) > 50)
    if q.sum() == 0: return None
    with torch.no_grad(): s = um(torch.from_numpy(x[None]), torch.from_numpy(x[None, 0])).view(L, 2, 4, 11)[:, :, :2].numpy()
    lv, ds = s[:, :, 0].reshape(L, 22), s[:, :, 1].reshape(L, 22); fe = [lv, ds]
    for h in (5, 20, 100, 400): a_ = 1 - 0.5 ** (1 / h); fe.append(lfilter([a_], [1, -(1 - a_)], ds, axis=0).astype(np.float32))
    p = np.asarray(P[g]).astype(np.float32); F = np.concatenate(fe + [x[:, 44:52], x[:, 104:], (np.arange(L) - last)[:, None].astype(np.float32), p], 1)
    return F[q], np.clip(np.asarray(VY[g]), -2, 2)[q], p[q], np.flatnonzero(q)
r3 = np.abs(UV - 0.657) < 0.03
A = [rows(g) for g in sp['v1'] if r3[g]]; A = [a for a in A if a is not None]
Fa = np.concatenate([a[0] for a in A]); Ya = np.concatenate([a[1] for a in A]); Pa = np.concatenate([a[2] for a in A]); print('righe di addestramento (V1, quiete tick grande)', len(Fa), flush=True)
v2 = sp['v2']; yv = np.asarray(VY[v2]); mv = np.asarray(VM[v2]); base = np.asarray(P[v2]).astype(np.float32); print('V2 prima:', round(score(yv, base, mv)[0], 4), flush=True)
B = {g: rows(g) for g in v2 if r3[g]}
for t in (0, 1):
    h = HGB(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=300, l2_regularization=1.0).fit(Fa, Ya[:, t] - Pa[:, t], sample_weight=np.abs(Ya[:, t]) + 0.05)
    for i, g in enumerate(v2):
        if B.get(g) is not None: base_t = B[g]; idx = base_t[3]; base[i, idx, t] = base_t[2][:, t] + h.predict(base_t[0]) * 0.0     # placeholder overwritten below
    B_pred = {g: h.predict(B[g][0]) for g in B if B[g] is not None}
    for alpha in (0.5, 1.0):
        out = np.asarray(P[v2]).astype(np.float32).copy()
        for i, g in enumerate(v2):
            if g in B_pred: out[i, B[g][3], t] = B[g][2][:, t] + alpha * B_pred[g]
        print(f't{t} specialista alpha={alpha}: V2 {score(yv, out, mv)[1][t]:.4f} (prima {score(yv, np.asarray(P[v2]).astype(np.float32), mv)[1][t]:.4f})', flush=True)
