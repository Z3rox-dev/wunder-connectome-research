"""Raw-structure audit on float32 parquet: per-column linear-run fraction (interpolation leak), exact linear dependencies,
a-column semantics vs past/future events (countdown leak test)."""
import numpy as np, pyarrow.parquet as pq, sys
sys.path.insert(0,'/workspace/cx'); from plots.forensic_common import *
from concurrent.futures import ThreadPoolExecutor
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
rs = np.random.RandomState(1); ids = np.sort(np.concatenate([rs.choice(np.flatnonzero(REG == g), 6, replace=False) for g in range(4)]))
def rd(g):
    p = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); t = p.read_row_group(int(g))
    return np.column_stack([t.column(i).to_numpy() for i in range(4, 116)]).astype(np.float64)
with ThreadPoolExecutor(12) as ex: XS = list(ex.map(rd, ids))
np.set_printoptions(linewidth=250, precision=3, suppress=True)
# 1) linear runs: d_t != 0 and d_t == d_{t-1} (to 1e-6 relative)
lin = np.zeros(112); chg = np.zeros(112)
for x in XS:
    d = np.diff(x, axis=0); nz = np.abs(d) > 1e-7
    same = (np.abs(d[1:] - d[:-1]) < 1e-6 * (1 + np.abs(d[1:]))) & nz[1:]
    lin += same.mean(0); chg += nz.mean(0)
lin /= len(XS); chg /= len(XS)
print('cols with linear-run frac > 0.01:', [(c, round(lin[c], 3), round(chg[c], 3)) for c in range(112) if lin[c] > 0.01])
# 2) exact linear dependencies: rank of centred data per block and overall
for x in XS[:4]:
    xc = x - x.mean(0); s = np.linalg.svd(xc / (xc.std(0) + 1e-12), compute_uv=False)
    print('singular values (smallest 6) / largest:', (s[-6:] / s[0]))
# 3) a-columns vs time-since-last / time-until-next a6 event (i0 quote change, col 110 sentinel) ; partial correlations
def since_until(ev):
    T = len(ev); idx = np.arange(T)
    last = np.maximum.accumulate(np.where(ev, idx, -10**6)); nxt = np.minimum.accumulate(np.where(ev, idx, 10**7)[::-1])[::-1]
    return np.log1p(np.minimum(idx - last, 10**5)), np.log1p(np.minimum(nxt - idx, 10**5))
print('partial corr of each column with log(rows until next event) given log(rows since last event) and its own lag; events: a5,a6,a7 sentinels')
for evc in (109, 110, 111):
    R = []
    for x in XS:
        ev = x[:, evc] < -5; s, u = since_until(ev); ok = (s < 11) & (u < 11)
        rows = []
        for c in list(range(104, 112)) + [0, 22, 44, 48, 52, 74]:
            y = x[ok, c]; A = np.c_[np.ones(ok.sum()), s[ok], s[ok] ** 2, np.r_[x[0, c], x[:-1, c]][ok]]
            r1 = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]; r2 = u[ok] - A @ np.linalg.lstsq(A, u[ok], rcond=None)[0]
            rows.append(np.corrcoef(r1, r2)[0, 1] if r1.std() > 0 else 0)
        R.append(rows)
    print('event col', evc, 'cols', list(range(104, 112)) + [0, 22, 44, 48, 52, 74]); print('   ', np.nanmean(R, 0))
