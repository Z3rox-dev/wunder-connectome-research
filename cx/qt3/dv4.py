"""dv block: finalize.  Ladder directions a, b, c, d have Gram [[2,-1,0,0],[-1,1,0,0],[0,0,2,-1],[0,0,-1,1]] -> orthonormal sources  Q = [a+b, b, c+d, d].
   Refit the knots with all confidently-integer rows, then report integrality / sparsity over all rows.  Saves dv_final.pkl"""
import numpy as np, sys, pickle
np.set_printoptions(linewidth=250, precision=5, suppress=True)
d = pickle.load(open('/workspace/cx/qt3/dv_exact.pkl', 'rb')); A = d['A']; G0 = d['G']; elo = d['elo']; ehi = d['ehi']; An = np.minimum(A, 0); Ap = np.maximum(A, 0)
lam = np.mean([-(An[:, i] @ An[:, j]) / (An[:, i] @ Ap[:, j] + Ap[:, i] @ An[:, j]) for i, j in ((0, 2), (0, 3), (1, 2), (1, 3)) if abs(An[:, i] @ Ap[:, j] + Ap[:, i] @ An[:, j]) > 1e-9]); ls = [-(An[:, i] @ An[:, j]) / (An[:, i] @ Ap[:, j] + Ap[:, i] @ An[:, j]) for i, j in ((0, 2), (0, 3), (1, 2), (1, 3))]
print('lambda from the four zero conditions:', np.array(ls), '(b.c, b.d need the quadratic term; shown for info)')
def gram(l): B = An + l * Ap; return B.T @ B
from scipy.optimize import minimize_scalar
T = np.array([[2, -1, 0, 0], [-1, 1, 0, 0], [0, 0, 2, -1], [0, 0, -1, 1.]])
f = lambda l: np.abs(gram(l) / gram(l)[3, 3] - T).max(); o = minimize_scalar(f, bounds=(2.5, 3.6), method='bounded', options=dict(xatol=1e-10)); lam = o.x; Gm = gram(lam); s = np.sqrt((Gm[1, 1] + Gm[3, 3] + Gm[0, 0] / 2 + Gm[2, 2] / 2) / 4)
B = (An + lam * Ap) / s; print('lambda', lam, 'max deviation of the Gram matrix from the integer target', np.abs(B.T @ B - T).max()); print(B.T @ B)
Q = np.column_stack([B[:, 0] + B[:, 1], B[:, 1], B[:, 2] + B[:, 3], B[:, 3]]); U_, _, Vt = np.linalg.svd(Q); Qo = U_ @ Vt; print('Q (columns: e=a+b, b, f=c+d, d)\n', Q, '\n|Q - nearest orthonormal| max', np.abs(Q - Qo).max()); Q = Qo
G = [np.where(np.arange(100) <= elo[r], G0[r], G0[r] * lam) / s for r in range(4)]
def gfun(Gr, P):
    k = np.clip(np.floor(P), 0, 98).astype(int); f_ = P - k; return (1 - f_) * Gr[k] + f_ * Gr[k + 1]
def refit(r, X, W):
    """LS for the knots of regime r given integer source vectors W (n,4): interp(G; P_j) = (Q W)_j"""
    Gr = G[r].copy(); tgt = W @ Q.T
    for side in (0, 1):
        idx = np.arange(0, elo[r]) if side == 0 else np.arange(ehi[r] + 1, 100); pos = {k: i for i, k in enumerate(idx)}; rows = []; y = []
        Pm = X.ravel(); tm = tgt.ravel(); sel = (Pm < elo[r]) if side == 0 else (Pm > ehi[r]); Pm = Pm[sel]; tm = tm[sel]; k = np.clip(np.floor(Pm), 0, 98).astype(int); f_ = Pm - k
        M = np.zeros((len(Pm), len(idx))); 
        for kk, wt in ((k, 1 - f_), (k + 1, f_)):
            ok = np.isin(kk, idx); M[np.flatnonzero(ok), np.searchsorted(idx, kk[ok])] += wt[ok]
        # weight each equation by the inverse local slope so that all bins count in lots precision
        sl = np.abs(Gr[k + 1] - Gr[k]) + 1e-3; wgt = 1 / np.maximum(sl * 2e-6, 1e-4)
        sol, *_ = np.linalg.lstsq(M * wgt[:, None], tm * wgt, rcond=None); cov = np.abs(M).sum(0) > 0; Gr[idx[cov]] = sol[cov]
    return Gr
for r in range(4):
    P = np.load(f'/workspace/cx/qt3/P_r{r}.npy'); rest = (elo[r] + ehi[r]) / 2
    for it in range(3):
        stats = []
        for nm, c0 in (('i0', 4), ('i1', 12)):
            dv = P[:, c0:c0 + 4]; nr = (np.abs(dv - rest) > 1e-6).any(1); X, cnt = np.unique(dv[nr], axis=0, return_counts=True); u = gfun(G[r], X); w = u @ Q; wr = np.round(w)
            k = np.clip(np.floor(X), 0, 98).astype(int); tolu = 0.02 + 4e-6 * np.abs(G[r][k + 1] - G[r][k]); tol = tolu.max(1) * 2; good = (np.abs(w - wr) < tol[:, None]).all(1)
            stats.append((nm, X, cnt, w, wr, good, tol))
        if it < 2:
            Xa = np.concatenate([s_[1][s_[5]] for s_ in stats]); Wa = np.concatenate([s_[4][s_[5]] for s_ in stats]); Xu, ii = np.unique(Xa, axis=0, return_index=True); G[r] = refit(r, Xu, Wa[ii])
    for nm, X, cnt, w, wr, good, tol in stats:
        n = cnt.sum(); small = np.abs(wr).max(1) <= 200; nz = (wr != 0).sum(1)
        print(f'regime {r} {nm}: non-rest rows {n}, distinct states {len(X)} | rows with all 4 sources integer within tolerance: {cnt[good].sum() / n:.4f} (states {good.mean():.4f}); among |w|<=200: {cnt[good & small].sum() / max(cnt[small].sum(), 1):.4f}; |w - round| quantiles 50/90/99% (rows, |w|<=200): {np.round(np.quantile(np.repeat(np.abs(w - wr).max(1)[small], np.minimum(cnt[small], 50)), [.5, .9, .99]), 5)}')
        print(f'      number of non-zero sources per row: ' + ' '.join(f'{k_}:{cnt[nz == k_].sum() / n:.3f}' for k_ in range(5)))
        pats, pc = np.unique(np.sign(wr[good]).astype(int), axis=0, return_counts=False), None
        sg = np.sign(wr).astype(int); code = ((sg + 1) * 3 ** np.arange(4)).sum(1); uc = np.unique(code); tot = np.array([cnt[(code == c) & good].sum() for c in uc]); o = np.argsort(-tot)[:10]
        print('      sign patterns of (e, b, f, d) by row share: ' + ' '.join(f'{tuple(((uc[i] // 3 ** np.arange(4)) % 3 - 1).tolist())}:{tot[i] / n:.3f}' for i in o))
    print(f'   knots low {np.round(G[r][:elo[r] + 1], 4)}\n   knots high {np.round(G[r][ehi[r]:], 4)}', flush=True)
pickle.dump(dict(G=G, Q=Q, elo=elo, ehi=ehi), open('/workspace/cx/qt3/dv_final.pkl', 'wb'))
