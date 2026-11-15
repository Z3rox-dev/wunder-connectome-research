"""dp half (cols 44-47 / 96-99), all regimes: sources (a, da, b, db) in half ticks: a = (trade price of the row if any, else ask) - mid, b = (trade price if any, else bid) - mid, da/db = one-row differences.
Rotation Q4 (4x4 orthonormal, columns = a, da, b, db) from the r1 fit (dp_r1.npz); per regime: absolute knots by monotone LS on quiet states, then lattice snapping over all rows (tails included).
usage: dp3.py NSEQ -> runs/qdp.pt"""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
from scipy.optimize import lsq_linear
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
NS = int(sys.argv[1]); np.set_printoptions(linewidth=250, precision=4, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
qp = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); PA0 = (qp['A0'] / qp['nw']).numpy(); KN = np.arange(100.0)
g = np.load('dp_r1.npz'); B = g['B']; c = np.sqrt((B[:, 2] ** 2).sum()); V = B[:, 1:] / c; E = np.stack([V[:, 0] / np.sqrt(2), V[:, 1], V[:, 2]], 1); nvec = np.linalg.svd(np.concatenate([E, np.zeros((4, 1))], 1))[0][:, 3]
Q4 = np.stack([V[:, 0] / 2 + nvec / np.sqrt(2), V[:, 1], -V[:, 0] / 2 + nvec / np.sqrt(2), V[:, 2]], 1); print('Q4 orthonormality error', np.abs(Q4.T @ Q4 - np.eye(4)).max())
def load(R, ns, seed):
    rs = np.random.RandomState(seed); seqs = np.flatnonzero(rv == R); seqs = seqs[rs.permutation(len(seqs))[:ns]]; PQ = qp['q'].numpy()[R]; Pq = []; Mq = []; Pall = []
    for s in seqs:
        for lo in (0, 52):
            cols = list(range(lo, lo + 11)) + list(range(lo + 44, lo + 52)); t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c_] for c_ in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c_]].to_numpy() for c_ in cols]).astype(np.float64)
            mb = np.round(np.interp(ndtr(z[:, :11]) * 99, KN, PQ) @ PA0.T); e = mb[:, 0]; d1 = -mb[:, 1]; dd = np.diff(d1, prepend=d1[0]); P = ndtr(z[:, 11:15]) * 99; dv = z[:, 15:19]
            rest = np.abs(dv - np.median(dv, 0)).max(1) < 1e-9; nt = rest & np.roll(rest, 1); nt[0] = False; Pq.append(P[nt]); Mq.append(np.stack([d1, e + dd, -d1, e - dd], 1)[nt]); Pall.append(P)
    return np.concatenate(Pq), np.concatenate(Mq), np.concatenate(Pall)
def solve(P, Mi, wts, q_old):
    Y = (Mi @ Q4.T).ravel(); Pv = P.ravel(); W = np.repeat(wts, 4); X = np.concatenate([np.ones((len(Pv), 1)), np.clip(Pv[:, None] - KN[None, :99], 0, 1)], 1); vis = np.concatenate([[True], (X[:, 1:] ** 2).sum(0) > 1e-12])
    r = lsq_linear(X[:, vis] * W[:, None], Y * W, bounds=(np.where(np.arange(vis.sum()) == 0, -np.inf, 0), np.inf), method='trf', tol=1e-13, max_iter=500); x = np.zeros(100); x[vis] = r.x
    if q_old is not None: x[1:][~vis[1:]] = np.diff(q_old)[~vis[1:]]
    return x[0] + np.concatenate([[0], np.cumsum(x[1:])]), np.abs(X[:, vis] @ r.x - Y).max(), int(vis[1:].sum())
QT = np.zeros((4, 100))
for R in range(4):
    Pq, Mq, Pall = load(R, NS, 5); st, idx, cnt = np.unique(np.round(Pq, 7), axis=0, return_index=True, return_counts=True); q, res, nb = solve(st, Mq[idx], np.sqrt(np.minimum(cnt, 500.0)), None)
    print(f'r{R}: quiet states {len(st)} | fit residual max {res:.5f} | bins fitted {nb}', flush=True)
    sa, ca = np.unique(np.round(Pall, 7), axis=0, return_counts=True); live = (sa.min(1) > 1e-7) & (sa.max(1) < 99 - 1e-7); sa = sa[live]; ca = ca[live]
    for it, tol in enumerate((.3, .25, .2, .15, .1, .05, .03, .03)):
        m = np.interp(sa, KN, q) @ Q4; mr = np.round(m); ok = np.abs(m - mr).max(1) < tol; q, res, nb = solve(sa[ok], mr[ok], np.sqrt(np.minimum(ca[ok], 500.0)), q)
    m = np.interp(sa, KN, q) @ Q4; ok = np.abs(m - np.round(m)).max(1) < .03; print(f'   all rows (not clipped): integer within .03 on the 4 sources: {ca[ok].sum() / ca.sum():.4f} | bins fitted {nb} | dq[0] {q[1] - q[0]:.1f} dq[98] {q[99] - q[98]:.1f}', flush=True); QT[R] = q
    _, _, Pf = load(R, 10, 77); m = np.interp(Pf, KN, q) @ Q4; okf = (np.abs(m - np.round(m)).max(1) < .03); live = (Pf.min(1) > 1e-7) & (Pf.max(1) < 99 - 1e-7); print(f'   FRESH: rows integer {okf[live].mean():.4f} (clipped rows {1 - live.mean():.5f}) | a == -b share {np.mean(np.round(m[live, 0]) == -np.round(m[live, 2])):.3f}')
torch.save({'q': torch.tensor(QT), 'Q': torch.tensor(Q4), 'sources': '(a, da, b, db) half ticks; cols 44-47 (i0), 96-99 (i1)'}, '/workspace/cx/runs/qdp.pt'); print('saved runs/qdp.pt')
