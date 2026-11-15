"""Price block, step G8: (a) r2/r3 maps by STATE snapping from absolute anchors (base state = dense spread-1 book, same integer vector as r1); (b) the two extreme bins of every regime from rows with one tail column
(1-D integrality search); (c) final check on fresh sequences.  usage: pxG8.py NSEQ -> qt2/qpx2.npz (q (4,100) absolute knot values, A0, A1, nw)"""
import numpy as np, sys, pyarrow.parquet as pq, time
from scipy.special import ndtr
from scipy.optimize import lsq_linear
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
NS = int(sys.argv[1]); np.set_printoptions(linewidth=250, precision=3, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); cols = list(range(22)) + list(range(52, 74)); KN = np.arange(100.0)
g = np.load('/workspace/cx/qt2/qpx.npz'); A = [g['A0'], g['A1']]; nw = float(g['nw']); Q = np.stack([g['c0'][R] + np.concatenate([[0], np.cumsum(g['dq'][R])]) for R in range(4)])
MB = [np.array([0, -5, -3, -1, -9, -7, -11, -19, -17, -15, -13.]), np.array([0, -5, -3, -1, -11, -19, -9, -7, -17, -13, -15.])]
def states(R, ns, seed):
    rs = np.random.RandomState(seed); seqs = np.flatnonzero(rv == R); seqs = seqs[rs.permutation(len(seqs))[:ns]]; S = [[], []]
    for s in seqs:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols]).astype(np.float64); P = ndtr(z) * 99
        for i0 in (0, 22):
            for sd in (0, 1): S[sd].append(P[:, i0 + sd * 11:i0 + sd * 11 + 11])
    out = []
    for sd in (0, 1): st, c = np.unique(np.round(np.concatenate(S[sd]), 7), axis=0, return_counts=True); out.append((st, c))
    return out
def dec(q, P, sd): return (np.interp(P, KN, q) / nw) @ A[sd].T
def body(P): return (P.min(1) >= 1 - 1e-9) & (P.max(1) <= 98 + 1e-9)
def share(q, ST):
    num = den = numb = denb = 0
    for sd in (0, 1):
        st, c = ST[sd]; m = dec(q, st, sd); ok = np.abs(m - np.round(m)).max(1) < .03; b = body(st); num += c[ok].sum(); den += c.sum(); numb += c[ok & b].sum(); denb += c[b].sum()
    return num / den, numb / denb, 1 - denb / den
t0 = time.time(); STS = {R: states(R, NS, 11) for R in range(4)}
# (a) r2 / r3: anchors + state snapping
for R in (2, 3):
    ST = STS[R]; pa = []; ua = []
    for sd in (0, 1): st, c = ST[sd]; b = st[c.argmax()]; pa.append(b); ua.append(nw * (MB[sd] @ A[sd]))
    pa = np.concatenate(pa); ua = np.concatenate(ua); o = np.argsort(pa); print(f'r{R}: base anchors monotone: {bool((np.diff(ua[o]) > -1e-6).all())} | P {pa[o].round(1)}')
    sl = np.median(np.diff(ua[o]) / np.diff(pa[o])); q = np.interp(KN, pa[o], ua[o]); q[KN < pa[o][0]] = ua[o][0] - (pa[o][0] - KN[KN < pa[o][0]]) * sl; q[KN > pa[o][-1]] = ua[o][-1] + (KN[KN > pa[o][-1]] - pa[o][-1]) * sl
    for it, tol in enumerate((.4, .35, .3, .3, .25, .2, .15, .1, .05, .03, .03)):
        rows = []; tg = []; wts = []; ns_ = 0; nt = 0
        for sd in (0, 1):
            st, c = ST[sd]; b = body(st); m = dec(q, st, sd); mr = np.round(m); ok = (np.abs(m - mr).max(1) < tol) & b; ns_ += c[ok].sum(); nt += c[b].sum(); rows.append(st[ok]); tg.append(nw * (mr[ok] @ A[sd])); wts.append(np.repeat(np.sqrt(np.minimum(c[ok], 400.0))[:, None], 11, 1))
        Pv = np.concatenate(rows).ravel(); Y = np.concatenate(tg).ravel(); W = np.concatenate(wts).ravel(); X = np.concatenate([np.ones((len(Pv), 1)), np.clip(Pv[:, None] - KN[None, :99], 0, 1)], 1)
        if len(Pv) > 400000: ii = np.random.RandomState(it).permutation(len(Pv))[:400000]; X, Y, W = X[ii], Y[ii], W[ii]
        vis = np.concatenate([[True], (X[:, 1:] ** 2).sum(0) > 1e-9]); r = lsq_linear(X[:, vis] * W[:, None], Y * W, bounds=(np.where(np.arange(vis.sum()) == 0, -np.inf, 0), np.inf), method='trf', tol=1e-13, max_iter=300)
        x = np.zeros(100); dq_old = np.diff(q); x[vis] = r.x; x[1:][~vis[1:]] = dq_old[~vis[1:]]; q = x[0] + np.concatenate([[0], np.cumsum(x[1:])])
        print(f'  r{R} it{it} tol {tol}: body rows snapped {ns_ / nt:.4f} | distinct states used {sum(len(x_) for x_ in rows)} | bins fitted {vis[1:].sum()}', flush=True)
    Q[R] = q
# (b) extreme bins, every regime: rows with exactly one tail column on a side
for R in range(4):
    q = Q[R].copy(); ST = STS[R]
    for tail, (lo, hi, kn) in enumerate(((1e-7, 1 - 1e-9, 1), (98 + 1e-9, 99 - 1e-7, 98))):
        xs = []; ts = []
        for sd in (0, 1):
            st, c = ST[sd]; intail = (st > lo) & (st < hi); other = (st < 1 - 1e-9) | (st > 98 + 1e-9); sel = np.flatnonzero((intail.sum(1) == 1) & (other.sum(1) == 1)); sel = sel[np.argsort(-c[sel])[:400]]
            for i in sel:
                j = int(intail[i].argmax()); p = st[i].copy(); x = abs(p[j] - kn); p[j] = kn; m0 = dec(q, p[None], sd)[0]; a = A[sd][:, j] / nw * (1 if tail else -1); tt = np.arange(0, 6000, .004); best = (9, 0)
                for ch in np.array_split(tt, 12):
                    M = m0[None] + ch[:, None] * a[None]; cst = np.abs(M - np.round(M)).max(1); k_ = cst.argmin()
                    if cst[k_] < best[0]: best = (cst[k_], ch[k_])
                if best[0] < .03: xs.append(x); ts.append(best[1])
        xs = np.array(xs); ts = np.array(ts)
        if len(xs) < 5: print(f'r{R} tail {tail}: only {len(xs)} rows decoded'); continue
        s = np.median(ts / xs); fitq = np.abs(ts - s * xs) / np.maximum(ts, 1); print(f'r{R} tail bin {0 if tail == 0 else 98}: rows decoded {len(xs)} | width (slope) {s:.3f} | linearity: relative deviation quantiles 50/90% {np.quantile(fitq, [.5, .9]).round(5)} | x range {xs.min():.4f}..{xs.max():.4f}', flush=True)
        if tail: q[99] = q[98] + s
        else: q[0] = q[1] - s
    Q[R] = q
np.savez('/workspace/cx/qt2/qpx2.npz', q=Q, A0=A[0], A1=A[1], nw=nw)
# (c) fresh sequences
for R in range(4):
    a_, b_, c_ = share(Q[R], states(R, 12, 99)); print(f'r{R} FRESH: rows with all 11 coordinates of a side integer within .03: {a_:.4f} | body rows {b_:.4f} | share of side-rows with a column in the extreme bins {c_:.4f}')
print('done', round(time.time() - t0), 's')
