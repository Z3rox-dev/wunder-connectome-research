"""Bid/ask source twins: behavioural signature per decoded volume source (refit map, i0 blocks), Hungarian matching bid->ask per regime, margin of the matching.
Signature: P(change), median |inc|, P(inc>0), level IQR, P(change | i0 price-block change), P(change | trade on own side), P(change | trade on other side), P(change at t | change at t-1 of any source), lag-1 autocorr of the change indicator."""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
sys.path.insert(0, '/workspace/cx/qt3'); import decode_trade as DT
o = np.load('vrefit_out.npz'); Q = o['Q']; A = [o['A0'], o['A1']]; KN = np.arange(100.0)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
np.set_printoptions(linewidth=220, precision=3, suppress=True)
names = ['P(chg)', 'med|inc|', 'P(inc>0)', 'lvIQR', 'P(chg|px)', 'P(chg|own trade)', 'P(chg|other trade)', 'P(chg|prev any)', 'acf1']
for R in (3, 0, 1):
    sig = {0: [], 1: []}
    for s in np.flatnonzero(rv == R)[:20]:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in list(range(0, 22)) + list(range(22, 44)) + [48, 49, 50, 51]]); Z = np.column_stack([t[n_].to_numpy() for n_ in t.column_names]).astype(np.float64)
        px = np.r_[False, (Z[1:, :22] != Z[:-1, :22]).any(1)]; w = DT.decode_dv(Z[:, 44:48], R, integer=True); tr_ask = w[:, 0] > 0; tr_bid = w[:, 2] > 0
        for sd in (0, 1):
            P = ndtr(Z[:, 22 + 11 * sd:33 + 11 * sd]) * 99; n = np.interp(P, KN, Q[R]) @ A[sd]; dn = np.r_[np.zeros((1, 11)), np.diff(n, axis=0)]; ch = np.abs(dn) > 0.5; anyp = np.r_[False, ch[:-1].any(1)]
            own = tr_bid if sd == 0 else tr_ask; oth = tr_ask if sd == 0 else tr_bid; f = []
            for k in range(11):
                c = ch[:, k]; inc = dn[c, k]
                f.append([c.mean(), np.median(np.abs(inc)) if len(inc) else 0, (inc > 0).mean() if len(inc) else .5, np.subtract(*np.quantile(n[:, k], [.75, .25])), c[px].mean(), c[own].mean() if own.any() else 0, c[oth].mean() if oth.any() else 0, c[anyp].mean(), np.corrcoef(c[1:], c[:-1])[0, 1] if c.std() > 0 else 0])
            sig[sd].append(f)
    Sb = np.nanmean(np.array(sig[0]), 0); Sa = np.nanmean(np.array(sig[1]), 0)
    X = np.concatenate([Sb, Sa]); Xl = X.copy(); Xl[:, [1, 3]] = np.log1p(np.abs(Xl[:, [1, 3]])); mu = Xl.mean(0); sd_ = Xl.std(0) + 1e-9; Zb = (Xl[:11] - mu) / sd_; Za = (Xl[11:] - mu) / sd_
    Cst = ((Zb[:, None] - Za[None]) ** 2).sum(-1); ri, ci = linear_sum_assignment(Cst); tot = Cst[ri, ci].sum()
    alt = []
    for i in range(11):                           # margin: cost increase when bid source i is forbidden its match
        C2 = Cst.copy(); C2[i, ci[i]] = 1e9; r2, c2 = linear_sum_assignment(C2); alt.append(C2[r2, c2].sum() - tot)
    print(f'=== R{R}: matching bid source -> ask source (cost, margin when forbidden)')
    for i in range(11): print(f'   bid {i:2d} -> ask {ci[i]:2d}  cost {Cst[i, ci[i]]:.2f}  margin {alt[i]:.2f}  | bid sig {Sb[i].round(3)}  ask sig {Sa[ci[i]].round(3)}')
