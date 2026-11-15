"""Soft saturation of the volume columns: float32 values keep varying (1e-5..1e-3) near the asymptote (~2.32-2.35), float16 erases it.
Tail depth features d = -log10(M_c + 1e-6 - x) (upper) / -log10(x - m_c + 1e-6) (lower) for |x| near saturation, from float32 parquet.
Test: do they explain the model residual (ENS_T12H3b) on scored rows?  Weighted ridge on [model output, depths], fit on half the
sequences, test on the other half; also the same with float16 values (control: no tail detail)."""
import sys, numpy as np, pyarrow.parquet as pq
sys.path.insert(0, '/workspace/cx'); from common import *
from concurrent.futures import ThreadPoolExecutor
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); X16 = np.load(D + 'valid_x.npy', mmap_mode='r'); sp = splits()
U = np.load(D + 'valid_unit.npy'); P = np.load('/dev/shm/q_ENS_T12H3b.npz')['v']
REG = float(sys.argv[1]) if len(sys.argv) > 1 else 0.657
ids = np.flatnonzero(np.abs(U - REG) < 0.03); rs = np.random.RandomState(0); ids = np.sort(rs.choice(ids, min(320, len(ids)), replace=False))
C = list(range(22, 44)) + list(range(74, 96))
def read(g):
    pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); t = pf.read_row_group(int(g)).to_pandas()
    cols = [c for c in t.columns if c not in ('seq_ix', 'step_in_seq', 'need_prediction', 'is_scored', 't0', 't1')]
    return t[cols].to_numpy(np.float32)[:, C]
with ThreadPoolExecutor(16) as ex: X32 = list(ex.map(read, ids))
allv = np.concatenate([x[::7] for x in X32]); Mx = allv.max(0) + 1e-6; Mn = allv.min(0) - 1e-6
def depth(x):
    up = np.where(x > 2.25, -np.log10(np.maximum(Mx - x, 1e-7)) - 1.0, 0.0); lo = np.where(x < -2.25, -np.log10(np.maximum(x - Mn, 1e-7)) - 1.0, 0.0)
    return np.c_[up, lo]
F32, F16, Y_, W_, P_, S_ = [], [], [], [], [], []
def dyn(dfull, r):
    return np.concatenate([dfull[r]] + [dfull[r] - dfull[np.maximum(r - k, 0)] for k in (1, 10, 50)], 1)
for j, g in enumerate(ids):
    m = np.asarray(VM[g], np.float32) * (np.arange(L) >= 99); r = np.flatnonzero(m > 0.05)
    d32 = depth(X32[j]); d16 = depth(np.asarray(X16[g], np.float32)[:, C])
    F32.append(dyn(d32, r)); F16.append(dyn(d16, r)); Y_.append(np.clip(np.asarray(VY[g], np.float32)[r], -2, 2)); W_.append(m[r]); P_.append(np.clip(P[g][r].astype(np.float32), -2, 2)); S_.append(np.full(len(r), g))
F32, F16, Y_, W_, P_, S_ = map(np.concatenate, (F32, F16, Y_, W_, P_, S_))
inA = np.isin(S_, ids[::2]); inB = ~inA
print(f'regime {REG}: {len(ids)} seqs, rows {len(Y_)}; rows with any tail depth > 0 (float32): {(np.abs(F32).sum(1) > 0).mean():.3f}; mean nonzero depth {np.abs(F32[F32 != 0]).mean():.2f}')
def ridge(Z):
    out = []
    for t in range(2):
        y = Y_[:, t].astype(np.float64); w = (np.abs(y) * W_).astype(np.float64)
        F = np.c_[P_[:, t], Z].astype(np.float64); mu = (F[inA] * w[inA, None]).sum(0) / w[inA].sum(); F = F - mu; sd = np.sqrt((F[inA] ** 2 * w[inA, None]).sum(0) / w[inA].sum()) + 1e-6; F = F / sd
        A = F[inA] * np.sqrt(w[inA, None]); b = (y[inA] - (y[inA] * w[inA]).sum() / w[inA].sum()) * np.sqrt(w[inA]); best = -9
        for lam in (1e1, 1e2, 1e3, 1e4):
            beta = np.linalg.solve(A.T @ A + lam * np.eye(F.shape[1]), A.T @ b); pr = F[inB] @ beta; yy = y[inB]; ww = w[inB]
            my, mp = (ww * yy).sum() / ww.sum(), (ww * pr).sum() / ww.sum(); best = max(best, (ww * (yy - my) * (pr - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pr - mp) ** 2).sum()))
        out.append(best)
    return np.mean(out)
b0 = 0.0
if 0: b0 = ridge(np.zeros((len(Y_), 0))); 
if 0: print(f'+ tail depths from float32: {ridge(F32) - b0:+.5f} | + tail depths from float16 (control): {ridge(F16) - b0:+.5f}')
nz = np.abs(F32).sum(1) > 0
if 0: print(f'+ float32 depths x (row has saturation) interaction with output: {ridge(np.c_[F32, F32 * P_[:, :1], F32 * P_[:, 1:]]) - b0:+.5f}')
# ---- GBM residual test (sequence-split, heavy regularisation): p' = p + a * gbm(resid | p, depths); a chosen on A's inner split
import lightgbm as lgb
def gbm_gain(Z, tag):
    res = []
    for t in range(2):
        y = Y_[:, t]; w = np.abs(y) * W_; r = y - P_[:, t]
        A_ids = np.unique(S_[inA]); fitA = np.isin(S_, A_ids[::2]); valA = inA & ~fitA
        Xf = np.c_[P_, Z]
        d = lgb.Dataset(Xf[fitA], r[fitA], weight=w[fitA]); dv = lgb.Dataset(Xf[valA], r[valA], weight=w[valA])
        m = lgb.train(dict(objective='l2', learning_rate=0.03, num_leaves=15, min_data_in_leaf=2000, feature_fraction=0.8, lambda_l2=10, verbose=-1), d, 600, valid_sets=[dv], callbacks=[lgb.early_stopping(50, verbose=False)])
        gA = m.predict(Xf[valA]); gB = m.predict(Xf[inB])
        def wp1(yy, pp, ww):
            my, mp = (ww * yy).sum() / ww.sum(), (ww * pp).sum() / ww.sum(); return (ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum())
        best_a = max((wp1(y[valA], P_[valA, t] + a * gA, w[valA]), a) for a in (0, .25, .5, 1.0))[1]
        res.append((wp1(y[inB], P_[inB, t] + best_a * gB, w[inB]) - wp1(y[inB], P_[inB, t], w[inB]), best_a, m.best_iteration))
    print(f'GBM residual {tag:28s}: t0 {res[0][0]:+.5f} (a {res[0][1]}, it {res[0][2]}) | t1 {res[1][0]:+.5f} (a {res[1][1]}, it {res[1][2]}) | mean {np.mean([r_[0] for r_ in res]):+.5f}', flush=True)
gbm_gain(np.zeros((len(Y_), 0)), 'model output only')
gbm_gain(F16, '+ depths float16 (control)')
gbm_gain(F32, '+ depths float32')
