"""Tail decode by integer snapping: rows with exactly ONE column of the block in an extreme bin (0 or 98).  n(u_j) = b + u_j * A[j,:] must be integer (11 sources).
Search u_j in a window around the map estimate; report unique solutions, the implied width (u_j vs tail fraction x), and the share of rows with >= 2 tail columns.  usage: tailsnap.py R block"""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
d = torch.load('/workspace/cx/runs/qtd_v3.pt', weights_only=False); L = d['L'].numpy(); A = d['A'].numpy(); C0 = d['c0'].numpy(); KN = np.arange(100.0)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
R = int(sys.argv[1]); B = int(sys.argv[2]); lo = (22, 33, 74, 85)[B]; Ab = A[B]; q = np.concatenate([[0], np.cumsum(np.exp(L[R]))]) + C0[R]
res = {0: [], 98: []}; nmulti = 0; nsingle = 0; ntail = 0; nrows = 0
for s in np.flatnonzero(rv == R)[:30]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(lo, lo + 11)]); P = ndtr(np.column_stack([t[n_].to_numpy() for n_ in t.column_names]).astype(np.float64)) * 99
    tl = (P < 1) | (P > 98); k = tl.sum(1); nrows += len(P); ntail += (k > 0).sum(); nmulti += (k >= 2).sum()
    for i in np.flatnonzero(k == 1)[::3]:
        j = int(tl[i].argmax()); p = P[i]; u = np.interp(p, KN, q); b = u @ Ab - u[j] * Ab[j]; a = Ab[j]; est = u[j]
        kk = int(np.abs(a).argmax()); W = max(200.0, 0.03 * abs(q[1] - q[0] if p[j] < 1 else q[99] - q[98]))
        m = np.arange(np.floor(b[kk] + a[kk] * (est - W)), np.ceil(b[kk] + a[kk] * (est + W)) + 1) if a[kk] > 0 else np.arange(np.floor(b[kk] + a[kk] * (est + W)), np.ceil(b[kk] + a[kk] * (est - W)) + 1)
        uj = (m - b[kk]) / a[kk]; N = b[None] + uj[:, None] * a[None]; err = np.abs(N - np.round(N)).max(1); sol = uj[err < .02]
        x = (1 - p[j]) if p[j] < 1 else (p[j] - 98); edge = q[1] if p[j] < 1 else q[98]
        res[0 if p[j] < 1 else 98].append((len(sol), sol[0] if len(sol) else np.nan, x, edge, est))
        nsingle += 1
print(f'R{R} block {B}: rows {nrows}, with a tail column {ntail / nrows:.4f}, with >= 2 tail columns {nmulti / nrows:.4f}; single-tail rows tested {nsingle}')
for kn, rr in res.items():
    if not rr: continue
    rr = np.array(rr); uniq = rr[:, 0] == 1; none = rr[:, 0] == 0
    print(f'  bin {kn}: rows {len(rr)} | unique integer solution {uniq.mean():.4f}, none {none.mean():.4f}, several {(rr[:, 0] > 1).mean():.4f}')
    if uniq.sum() > 5:
        u_, x_, e_ = rr[uniq, 1], rr[uniq, 2], rr[uniq, 3]; wimp = np.abs(u_ - e_) / np.maximum(x_, 1e-12); ok = x_ > 0.05
        if ok.sum() < 5: ok = x_ > 0
        print(f'     x range {x_.min():.2e}..{x_.max():.2e} | implied width |u - edge| / x: median {np.median(wimp[ok]):.2f}, rel. spread (IQR/median) {np.subtract(*np.quantile(wimp[ok], [.75, .25])) / np.median(wimp[ok]):.2e} | map width {abs(q[1] - q[0]) if kn == 0 else abs(q[99] - q[98]):.2f} | |solution - map estimate| median {np.median(np.abs(u_ - rr[uniq, 4])):.2f} lots')
