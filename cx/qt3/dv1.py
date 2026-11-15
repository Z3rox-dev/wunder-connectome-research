"""dv block, stage 1: single-source chains per sign pattern, in-cell pair equations  log|dP_j| = tau_pair + a_js - l^r_k  -> robust LS for a (16, common) and l (per regime, per bin)."""
import numpy as np, sys, pickle
np.set_printoptions(linewidth=250, precision=4, suppress=True)
PAT = [(-1, -1, -1, -1), (1, 1, -1, 1), (1, 1, -1, -1), (-1, 1, 1, 1)]
def chain(X, w, rest):
    """max-weight chain of states comonotone in all 4 columns (|P_j - rest| increasing together)."""
    Y = np.abs(X - rest); o = np.lexsort((Y[:, 3], Y[:, 2], Y[:, 1], Y[:, 0])); Y = Y[o]; w = w[o]; n = len(Y); best = w.astype(float).copy(); prev = -np.ones(n, int)
    for i in range(1, n):
        ok = (Y[:i] < Y[i]).all(1)
        if ok.any():
            c = np.where(ok, best[:i], -1); k = int(c.argmax()); best[i] = w[i] + c[k]; prev[i] = k
    i = int(best.argmax()); idx = []
    while i >= 0: idx.append(i); i = prev[i]
    return o[np.array(idx[::-1])]
out = {}
for r in range(4):
    P = np.load(f'/workspace/cx/qt3/P_r{r}.npy'); dv = np.concatenate([P[:, 4:8], P[:, 12:16]]); rest = np.median(dv, 0); assert np.ptp(rest) == 0; rest = rest[0]
    nr = (np.abs(dv - rest) > 1e-6).any(1); X, cnt = np.unique(dv[nr], axis=0, return_counts=True); sg = np.sign(np.round(X - rest, 6)).astype(int)
    lo = X[X < rest].max(); hi = X[X > rest].min(); print(f'regime {r}: rest {rest}, nonrest rows {nr.sum()}, distinct states {len(X)}, nearest values to the plateau: {lo:.4f} / {hi:.4f}', flush=True)
    out[r] = dict(rest=rest, chains=[])
    for s, pat in enumerate(PAT):
        m = (sg == np.array(pat)).all(1); Xs = X[m]; ws = cnt[m]
        if len(Xs) > 6000: keep = np.argsort(-ws)[:6000]; Xs = Xs[keep]; ws = ws[keep]
        ci = chain(Xs, ws, rest); C = Xs[ci]; wc = ws[ci]
        print(f'   source {s} pattern {pat}: states {m.sum()} (rows {cnt[m].sum()}), chain length {len(ci)} covering {wc.sum() / cnt[m].sum():.3f} of rows; first states: {C[0].round(3)} {C[1].round(3)} {C[2].round(3)}', flush=True)
        out[r]['chains'].append((C, wc))
pickle.dump(out, open('/workspace/cx/qt3/dv_chains.pkl', 'wb'))
