"""11-10 exact QT decode, step A (joint matching): slopes of the inverse QuantileTransformer (100 quantiles) per volume column and bin.
Inside a bin configuration the p-increments of a block are an exact linear image of integer lattice vectors: dp_i = du_i / (99 sl_i[b_i]).  Two events of one sequence with the
same lattice vector agree EXACTLY (1e-4) on every column whose bin is the same; a column j whose bin differs (b1 vs b2) then gives  log sl_j[b2] - log sl_j[b1] = log|dp_j(e1)| - log|dp_j(e2)|.
Output qt/constraints.npz: per (column, b1, b2): median, count, spread of the samples.   Usage: python stepA2.py NSEQ_PER_REGIME NPROC"""
import numpy as np, sys, os, time, pyarrow.parquet as pq
from scipy.special import ndtr
from multiprocessing import Pool
from collections import defaultdict
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
NS = int(sys.argv[1]); NP = int(sys.argv[2]); BLOCKS = ((22, 33), (33, 44), (74, 85), (85, 96)); TOL = 4e-4; KMIN = 5
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
rs = np.random.RandomState(0); idx = np.sort(np.concatenate([np.flatnonzero(rv == r)[rs.permutation((rv == r).sum())[:NS]] for r in range(4)]))
ALLC = [c for a, b in BLOCKS for c in range(a, b)]
def work(k):
    pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); out = defaultdict(list); nev = 0; nmatch = 0
    for s in idx[k::NP]:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in ALLC]); zall = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in ALLC]).astype(np.float64)
        for bi, (a, b) in enumerate(BLOCKS):
            z = zall[:, bi * 11:(bi + 1) * 11]; P = ndtr(z) * 99.0; B = np.clip(np.floor(P), 0, 98).astype(np.int64); dP = P[1:] - P[:-1]
            ev = (B[1:] == B[:-1]).all(1) & (dP != 0).any(1); d = dP[ev]; bb = B[1:][ev]; n = len(d); nev += n
            if n < 50: continue
            body = (bb >= 1) & (bb <= 97) & (d != 0)
            with np.errstate(divide='ignore'): L = np.log(np.abs(d))
            fi = np.argmax(body, 1); sg = np.sign(d[np.arange(n), fi]); sg[sg == 0] = 1; ds = d * sg[:, None]         # canonical sign: first usable coordinate positive
            code = np.where(body, np.round(L / TOL).astype(np.int64) * 2 + (ds > 0), -(10 ** 9))                        # columns in an extreme bin (or unchanged) are "don't care"
            zero = (d == 0); code = np.where(zero & (bb >= 1) & (bb <= 97), -(10 ** 9) + 1, code)                      # exact zeros in body bins must match as zeros
            for j in range(11):
                oth = [i for i in range(11) if i != j]
                if (d[:, j] == 0).all(): continue
                use = (body[:, oth].sum(1) >= KMIN) & (d[:, j] != 0)
                if use.sum() < 2: continue
                key = np.concatenate([bb[use][:, oth], code[use][:, oth]], 1); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
                bj = bb[use, j]; lj = L[use, j]; o = np.lexsort((bj, inv)); inv = inv[o]; bj = bj[o]; lj = lj[o]
                brk = np.flatnonzero(np.r_[True, (inv[1:] != inv[:-1]) | (bj[1:] != bj[:-1])]); cnt = np.diff(np.r_[brk, len(inv)]); g = inv[brk]; gb = bj[brk]
                gl = np.add.reduceat(lj, brk) / cnt                                                                     # mean log|dp_j| per (group, bin)
                # groups with >= 2 distinct bins
                gs = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]); ge = np.r_[gs[1:], len(g)]
                for s0, e0 in zip(gs, ge):
                    if e0 - s0 < 2: continue
                    for u in range(s0, e0):
                        for v in range(u + 1, min(e0, u + 4)):
                            out[(bi * 11 + j, int(gb[u]), int(gb[v]))].append((gl[u] - gl[v], min(cnt[u], cnt[v]))); nmatch += 1
    return dict(out), nev, nmatch
if __name__ == '__main__':
    t0 = time.time()
    with Pool(NP) as p: res = p.map(work, range(NP))
    allc = defaultdict(list)
    for r, _, _ in res:
        for kk, v in r.items(): allc[kk] += v
    print('events', sum(r[1] for r in res), 'matched pairs', sum(r[2] for r in res), 'distinct (col, b1, b2) edges', len(allc), 'time', round(time.time() - t0), flush=True)
    keys = np.array(list(allc.keys())); med = np.array([np.median([x[0] for x in allc[tuple(k)]]) for k in keys]); cnt = np.array([len(allc[tuple(k)]) for k in keys])
    spr = np.array([np.mean(np.abs(np.array([x[0] for x in allc[tuple(k)]]) - m) < 2e-3) for k, m in zip(keys, med)])
    np.savez('/workspace/cx/qt/constraints.npz', keys=keys, med=med, cnt=cnt, spr=spr)
    adj = keys[:, 2] - keys[:, 1] == 1; print('adjacent edges', adj.sum(), 'of', 44 * 98, '| edges with >= 5 samples', (cnt >= 5).sum(), '| share of samples within 2e-3 of the edge median: quantiles 10/50/90%', np.quantile(spr[cnt >= 5], [.1, .5, .9]))
    np.set_printoptions(linewidth=250, precision=4, suppress=True)
    for c in (0, 4, 3):
        m = (keys[:, 0] == c) & adj; o = np.argsort(keys[m, 1]); print('col', ALLC[c], 'adjacent shifts bins 0..7:', med[m][o][:8], 'n', cnt[m][o][:8]); print('      bins 90..97:', med[m][o][-8:], 'n', cnt[m][o][-8:], ' first bins', keys[m, 1][o][:3], 'last', keys[m, 1][o][-3:])
