"""dp block: test and fit the 'current / previous' additive structure without knowing the map.
   Hypothesis: state(t) is a function of (Y(t), Y(t-1)) and  u_j = alpha_j(Y(t)) + beta_j(Y(t-1))  with  u_j = g_r(P_j)  (one pooled piecewise-linear map per regime).
   Classes of Y are found by union-find over transitions (head of state t == tail of state t+1).  Linear LS for knots (plateaus tied) + class effects.
   usage: python dpA.py REGIME [NSEQ] [MAXSTATES]"""
import numpy as np, sys, pickle, pyarrow.parquet as pq, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.special import ndtr
from multiprocessing import Pool
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=250, precision=4, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
r = int(sys.argv[1]); NSQ = int(sys.argv[2]) if len(sys.argv) > 2 else 30; MAXS = int(sys.argv[3]) if len(sys.argv) > 3 else 6000; COLS = list(range(44, 48)) + list(range(96, 100))
def load(s):
    pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in COLS]); return np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in COLS])
if __name__ == '__main__':
    rs = np.random.RandomState(1); idx = np.sort(np.flatnonzero(rv == r)[rs.permutation((rv == r).sum())[:NSQ]])
    with Pool(3) as p: Z = p.map(load, idx)
    streams = [z[:, :4] for z in Z] + [z[:, 4:] for z in Z]; allz = np.ascontiguousarray(np.concatenate(streams)); key = allz.view([('', allz.dtype)] * 4).ravel()
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); S = uk.view(allz.dtype).reshape(-1, 4).astype(np.float64); P = ndtr(S) * 99; n = len(S); ids = np.split(inv, np.cumsum([len(s) for s in streams])[:-1])
    print(f'regime {r}: {len(streams)} streams, distinct dp states {n}, rest share {cnt.max() / cnt.sum():.3f}', flush=True)
    # union-find: node i = head of state i, node n+i = tail of state i
    par = np.arange(2 * n)
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    tr = set()
    for s in ids: tr.update(zip(s[:-1].tolist(), s[1:].tolist()))
    for a, b in tr:
        ra, rb = find(a), find(n + b)
        if ra != rb: par[ra] = rb
    hc = np.array([find(i) for i in range(n)]); tc = np.array([find(n + i) for i in range(n)]); cls, ci = np.unique(np.r_[hc, tc], return_inverse=True); hc = ci[:n]; tc = ci[n:]; nc = len(cls)
    pair = hc.astype(np.int64) * nc + tc; print(f'transitions {len(tr)}, classes {nc}, states {n}, distinct (head, tail) pairs {len(np.unique(pair))} (injective: {len(np.unique(pair)) == n})', flush=True)
    # which nodes are used both as head and tail
    rest = int(cnt.argmax()); print('rest state P', P[rest], 'head class == tail class:', hc[rest] == tc[rest])
    keep = np.argsort(-cnt)[:MAXS]; keep = keep[cnt[keep] >= 1]; ns = len(keep)
    # plateaus from the pooled set of distinct P values
    vals = np.unique(np.round(P.ravel(), 7)); knot_par = np.arange(100)
    def kfind(a):
        while knot_par[a] != a: knot_par[a] = knot_par[knot_par[a]]; a = knot_par[a]
        return a
    npl = 0
    for i, v in enumerate(vals):
        if abs(v * 2 - round(v * 2)) > 2e-6: continue
        lo = vals[i - 1] if i > 0 else 0.0; hi = vals[i + 1] if i + 1 < len(vals) else 99.0; v2 = round(v * 2) / 2
        k1 = np.floor(lo + 1e-6) + 1; k2 = np.ceil(hi - 1e-6) - 1; w = min(v2 - k1, k2 - v2)
        if w >= 0.5:
            a, b = int(round(v2 - w)), int(round(v2 + w)); npl += 1
            for k in range(a, b): 
                ra, rb = kfind(k), kfind(k + 1)
                if ra != rb: knot_par[ra] = rb
    kv = np.array([kfind(k) for k in range(100)]); ku, kidx = np.unique(kv, return_inverse=True); nk = len(ku); print(f'plateaus tied: {npl}; knot variables {nk} of 100', flush=True)
    # LS: sum_k w_k G[kidx[k]] - alpha_j(h) - beta_j(t) = 0 ; pins: G(rest col 0) = 0, G(rest col 3) = 1, beta_j(tail class of rest) = 0
    cu = np.unique(np.r_[hc[keep], tc[keep]]); cmap = -np.ones(nc, int); cmap[cu] = np.arange(len(cu)); ncu = len(cu); nv = nk + 8 * ncu; rows = []; cols = []; data = []; eq = 0
    for si in keep:
        for j in range(4):
            p = P[si, j]; k = min(int(np.floor(p)), 98); f = p - k
            for kk, wt in ((k, 1 - f), (k + 1, f)):
                if wt != 0: rows.append(eq); cols.append(kidx[kk]); data.append(wt)
            rows.append(eq); cols.append(nk + 8 * cmap[hc[si]] + j); data.append(-1.0); rows.append(eq); cols.append(nk + 8 * cmap[tc[si]] + 4 + j); data.append(-1.0); eq += 1
    M = sp.csr_matrix((data, (rows, cols)), shape=(eq, nv)); k0 = kidx[min(int(np.floor(P[rest, 0])), 98)]; k3 = kidx[min(int(np.floor(P[rest, 3])), 98)]
    pin = {k0: 0.0, k3: 1.0}; pin.update({nk + 8 * cmap[tc[rest]] + 4 + j: 0.0 for j in range(4)}); free = np.array([v for v in range(nv) if v not in pin]); rhs = -M[:, list(pin)] @ np.array(list(pin.values()))
    used = np.asarray(abs(M[:, free]).sum(0)).ravel() > 0; free = free[used]; Mf = M[:, free]; print(f'LS: equations {eq}, free unknowns {len(free)} (classes in use {ncu})', flush=True)
    sol = spl.lsqr(Mf, rhs, atol=1e-14, btol=1e-14, iter_lim=20000); th = np.zeros(nv); th[free] = sol[0]; th[list(pin)] = list(pin.values()); res = M @ th
    print(f'lsqr stop {sol[1]}, iterations {sol[2]}, residual: rms {np.sqrt((res ** 2).mean()):.2e}, max {np.abs(res).max():.2e}, share |res| < 1e-5: {np.mean(np.abs(res) < 1e-5):.4f}, < 1e-3: {np.mean(np.abs(res) < 1e-3):.4f} (scale: G(rest col3) - G(rest col0) = 1)', flush=True)
    wres = np.abs(res).reshape(-1, 4).max(1); print('row-weighted share of states fitted within 1e-4:', cnt[keep][wres < 1e-4].sum() / cnt[keep].sum())
    G = th[:nk][kidx]; pickle.dump(dict(r=r, G=G, kidx=kidx, th=th, nk=nk, cu=cu, hc=hc, tc=tc, cmap=cmap, P=P, cnt=cnt, keep=keep, res=res, rest=rest), open(f'/workspace/cx/qt3/dpA_r{r}.pkl', 'wb'))
    print('G knots:', np.round(G, 3))
