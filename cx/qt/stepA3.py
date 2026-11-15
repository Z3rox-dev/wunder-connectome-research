"""11-10 exact QT decode, step A (windowed exact matching).  Two in-bin events of one sequence/block carry the SAME lattice vector (up to sign) iff their p-increments agree
(ratio = +-1 within 3e-4) on every 'guard' column (same bin in both events, body bin, |dz| > 2e-3; at least 5 guards).  For such a pair every column j whose bin differs (b1 vs b2)
gives one exact sample of  log sl_j[b2] - log sl_j[b1] = log|dp_j(e1)| - log|dp_j(e2)|.     Usage: python stepA3.py NSEQ_PER_REGIME NPROC [K]  ->  qt/edges.npz"""
import numpy as np, sys, os, time, pyarrow.parquet as pq
from scipy.special import ndtr
from multiprocessing import Pool
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
NS = int(sys.argv[1]); NP = int(sys.argv[2]); K = int(sys.argv[3]) if len(sys.argv) > 3 else 150
BLOCKS = ((22, 33), (33, 44), (74, 85), (85, 96)); ALLC = [c for a, b in BLOCKS for c in range(a, b)]
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
rs = np.random.RandomState(0); idx = np.sort(np.concatenate([np.flatnonzero(rv == r)[rs.permutation((rv == r).sum())[:NS]] for r in range(4)]))
def work(k):
    pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); out = []; npair = 0; nev = 0
    for s in idx[k::NP]:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in ALLC]); zall = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in ALLC]).astype(np.float64)
        for bi in range(4):
            z = zall[:, bi * 11:(bi + 1) * 11]; P = ndtr(z) * 99.0; B = np.clip(np.floor(P), 0, 98).astype(np.int16); dP = P[1:] - P[:-1]; dZ = z[1:] - z[:-1]
            ev = (B[1:] == B[:-1]).all(1) & (dP != 0).any(1); d = dP[ev]; bb = B[1:][ev]; n = len(d); nev += n
            if n < 50: continue
            guard = (np.abs(dZ[ev]) > 2e-3) & (bb >= 1) & (bb <= 97); nz = d != 0
            with np.errstate(divide='ignore', invalid='ignore'): lg = np.log(np.abs(d))
            for off in range(1, min(K, n - 1) + 1):
                same = bb[:-off] == bb[off:]; g = same & guard[:-off] & guard[off:]; ng = g.sum(1)
                cand = (ng >= 5) & ~same.all(1)
                if not cand.any(): continue
                ci = np.flatnonzero(cand); d1 = d[:-off][ci]; d2 = d[off:][ci]; gg = g[ci]
                with np.errstate(divide='ignore', invalid='ignore'): r = np.where(gg, d1 / d2, np.nan)
                sg = np.sign(np.nanmedian(r, 1)); ok = (np.nanmax(np.abs(r - sg[:, None]), 1) < 3e-4)
                # non-guard columns that share a bin must agree at least loosely (2%), zeros must match zeros
                sm = same[ci] & ~gg; z1 = ~nz[:-off][ci]; z2 = ~nz[off:][ci]; ok &= ~(sm & (z1 != z2)).any(1)
                with np.errstate(divide='ignore', invalid='ignore'): r2 = np.where(sm & ~z1 & ~z2, d1 / d2, np.nan)
                ok &= ~(np.abs(r2 - sg[:, None]) > 0.02).any(1)
                if not ok.any(): continue
                ci = ci[ok]; npair += len(ci); diffc = ~same[ci] & nz[:-off][ci] & nz[off:][ci]; pi, cj = np.nonzero(diffc)
                if len(pi) == 0: continue
                i1 = ci[pi]; i2 = i1 + off
                out.append(np.column_stack([np.full(len(pi), bi * 11) + cj, bb[i1, cj], bb[i2, cj], lg[i1, cj] - lg[i2, cj]]))
    return (np.concatenate(out) if out else np.zeros((0, 4))), npair, nev
if __name__ == '__main__':
    t0 = time.time()
    with Pool(NP) as p: res = p.map(work, range(NP))
    E = np.concatenate([r[0] for r in res]); print('events', sum(r[2] for r in res), 'matched pairs', sum(r[1] for r in res), 'edge samples', len(E), 'time', round(time.time() - t0), flush=True)
    # orient edges b1 < b2
    sw = E[:, 1] > E[:, 2]; E[sw] = np.column_stack([E[sw, 0], E[sw, 2], E[sw, 1], -E[sw, 3]])
    key = (E[:, 0] * 10000 + E[:, 1] * 100 + E[:, 2]).astype(np.int64); o = np.argsort(key, kind='stable'); E = E[o]; key = key[o]
    uk, st, cnt = np.unique(key, return_index=True, return_counts=True); med = np.array([np.median(E[s:s + c, 3]) for s, c in zip(st, cnt)])
    mad = np.array([np.median(np.abs(E[s:s + c, 3] - m)) for s, c, m in zip(st, cnt, med)]); frac = np.array([np.mean(np.abs(E[s:s + c, 3] - m) < 1e-3) for s, c, m in zip(st, cnt, med)])
    col = uk // 10000; b1 = (uk // 100) % 100; b2 = uk % 100
    np.savez('/workspace/cx/qt/edges.npz', col=col, b1=b1, b2=b2, med=med, cnt=cnt, mad=mad, frac=frac)
    adj = (b2 - b1) == 1; print('distinct edges', len(uk), '| adjacent edges present', adj.sum(), 'of', 44 * 98, '| samples per edge quantiles 10/50/90%', np.quantile(cnt, [.1, .5, .9]))
    big = cnt >= 20; print('edges with >= 20 samples:', big.sum(), '| their MAD quantiles 50/90%:', np.quantile(mad[big], [.5, .9]), '| share of samples within 1e-3 of the median: quantiles 10/50/90%', np.quantile(frac[big], [.1, .5, .9]))
    np.set_printoptions(linewidth=250, precision=4, suppress=True)
    for c in (0, 4, 3, 11):
        m = (col == c) & adj; print('col', ALLC[c], 'adjacent bins', b1[m][-10:], 'shift', med[m][-10:], 'n', cnt[m][-10:], 'mad', mad[m][-10:])
