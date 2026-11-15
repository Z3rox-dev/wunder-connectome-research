"""Price block, step B0: with the fitted map G_r, look at the lattice of increments per side. usage: pxB0.py REGIME NSEQ"""
import numpy as np, sys, pyarrow.parquet as pq, collections
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
R = int(sys.argv[1]); NS = int(sys.argv[2]); np.set_printoptions(linewidth=250, precision=3, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); cols = list(range(22)) + list(range(52, 74))
g = np.load(f'/workspace/cx/qt2/G_r{R}.npz'); q = g['q']; w = g['w']; cov = g['cov']; okk = cov > 1e-9 * cov.max()
rs = np.random.RandomState(5); seqs = np.flatnonzero(rv == R); seqs = seqs[rs.permutation(len(seqs))[:NS]]; D = [[], []]; bad = 0; tot = 0
for s in seqs:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols]).astype(np.float64); P = ndtr(z) * 99
    k = np.clip(np.floor(P), 0, 98).astype(int); val = (okk[k] & okk[k + 1]).all(1); u = np.interp(P, np.arange(100.0), q); tot += len(val); bad += (~val).sum()
    for i0 in (0, 22):
        for sd in (0, 1):
            uu = u[:, i0 + sd * 11:i0 + sd * 11 + 11]; d = uu[1:] - uu[:-1]; m = (np.abs(d).max(1) > 1e-7) & val[1:] & val[:-1]; D[sd].append(d[m])
print(f'r{R}: rows with a column in an unfitted bin {bad / tot:.4f}')
for sd in (0, 1):
    d = np.concatenate(D[sd]); ws = w[sd * 11:sd * 11 + 11]; n2 = (ws ** 2).sum(); print(f'side {sd}: events {len(d)}, |w|^2 = {n2:.5f}; singular values of the increments:', np.linalg.svd(d[:50000], compute_uv=False)[:11].round(1))
    key = np.round(d / 1e-4).astype(np.int64); uq, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True); o = np.argsort(-cnt)[:14]; V = uq[o] * 1e-4
    print('  distinct increment vectors', len(uq), '| top counts', cnt[o]); print('  squared norms / |w|^2 of the top vectors:', ((V ** 2).sum(1) / n2).round(4)); print('  projections on w / |w|^2:', (V @ ws / n2).round(4))
    print('  Gram of top 8 / |w|^2:\n', (V[:8] @ V[:8].T / n2).round(3))
    nn = (d ** 2).sum(1) / n2; print('  squared norms of all increments / |w|^2: share within 0.005 of a multiple of 1/11:', np.mean(np.abs(nn * 11 - np.round(nn * 11)) < .055).round(3), '| of 1/4:', np.mean(np.abs(nn * 4 - np.round(nn * 4)) < .02).round(3), '| of 1/44:', np.mean(np.abs(nn * 44 - np.round(nn * 44)) < .1).round(3), '| quantiles', np.quantile(nn, [.1, .3, .5, .7, .9]).round(4))
