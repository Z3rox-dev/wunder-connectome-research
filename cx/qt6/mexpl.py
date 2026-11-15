"""Does a causal model of the mask on decoded features reproduce the t0/t1 asymmetry of the scored rows?  Logistic regression (V1 half of sequences -> fit, other half -> evaluate):
mean(t0 - t1) on true scored rows vs mean weighted by the predicted P(scored) over all rows; feature sets: symmetric only (a3, a5, a6, a0, spread, |imb|) vs + signed imbalance / volumes."""
import numpy as np, sys
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.argv = ['x', '60']; exec(open('/workspace/cx/qt6/mdrv.py').read().split("for R in range(4):")[0])
for R in range(4):
    F = {}; Y = []; T = []; SQ = []
    for s in np.flatnonzero(rv == R)[:60]:
        t = pf.read_row_group(int(s)); X = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(112)]).astype(np.float64); m = t['is_scored'].to_numpy().astype(bool)
        y = np.column_stack([t['t0'].to_numpy(), t['t1'].to_numpy()]).astype(np.float64) / U[s]; P = ndtr(X) * 99
        vb = SG[0][RK[0]][None] * (np.interp(P[:, 22:33], KN, QV[R]) @ AV[0])[:, RK[0]]; va = SG[1][RK[1]][None] * (np.interp(P[:, 33:44], KN, QV[R]) @ AV[1])[:, RK[1]]
        mb = (np.interp(P[:, 0:11], KN, QP[R]) / NW) @ AP[0].T; ma = (np.interp(P[:, 11:22], KN, QP[R]) / NW) @ AP[1].T
        lb = np.log2(np.maximum(vb[:, :3], 1)); la = np.log2(np.maximum(va[:, :3], 1)); imb = (vb[:, 0] - va[:, 0]) / np.maximum(vb[:, 0] + va[:, 0], 1)
        sym = np.c_[X[:, 107], X[:, 106], X[:, 109], X[:, 110], X[:, 104], -(np.round(mb[:, 1]) + np.round(ma[:, 1])), np.abs(imb), (lb + la), np.abs(lb - la)]
        asym = np.c_[imb, lb - la]
        F.setdefault('sym', []).append(sym[99:]); F.setdefault('asym', []).append(asym[99:]); Y.append(m[99:]); T.append(y[99:]); SQ.append(np.full(len(m) - 99, s))
    Y = np.concatenate(Y); T = np.concatenate(T); SQ = np.concatenate(SQ); S = np.concatenate(F['sym']); A_ = np.concatenate(F['asym']); half = (SQ % 2) == 0
    true = np.mean(T[Y & ~half, 0] - T[Y & ~half, 1]); allm = np.mean(T[~half, 0] - T[~half, 1])
    out = [f'R{R}: mean(t0-t1) true scored rows {true:+.3f}, all rows {allm:+.3f}']
    for nm, Z in (('symmetric features', S), ('+ signed imbalance', np.c_[S, A_])):
        mu = Z[half].mean(0); sd = Z[half].std(0) + 1e-9; clf = LogisticRegression(max_iter=2000, C=1.0).fit((Z[half] - mu) / sd, Y[half]); p = clf.predict_proba((Z[~half] - mu) / sd)[:, 1]
        wm = np.sum(p * (T[~half, 0] - T[~half, 1])) / p.sum(); out.append(f'{nm}: AUC {roc_auc_score(Y[~half], p):.3f}, weighted mean(t0-t1) {wm:+.3f}')
    print(' | '.join(out), flush=True)
