"""11-10 exact QT decode, step A: per-column, per-bin slopes of the inverse QuantileTransformer (100 quantiles) for the volume columns.
Inside bin b of column j the raw mixed value u_j is linear in p = Phi(z): du_j = 99 * sl_j[b] * dp_j.  The raw increments live on an integer lattice (same event types in adjacent
bins), so for adjacent bins the most common value of  log|dp_j| (bin b) - log|dp_j| (bin b+1)  over pairs of events of one sequence is exactly  log sl_j[b+1] - log sl_j[b].
Output: qt/slopes_{tag}.npz  (shift histograms' modes, counts, cumulative log-slopes).   Usage: python stepA.py NSEQ_PER_REGIME NPROC"""
import numpy as np, sys, os, time, pyarrow.parquet as pq
from scipy.special import ndtr
from multiprocessing import Pool
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
NS = int(sys.argv[1]); NP = int(sys.argv[2]); COLS = list(range(22, 44)) + list(range(74, 96)); NC = len(COLS)
LO, HI, ST = -6.5, 6.5, 2.5e-4; NB = int(round((HI - LO) / ST)); MAXE = 200; MINE = 20
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
rs = np.random.RandomState(0); idx = np.sort(np.concatenate([np.flatnonzero(rv == r)[rs.permutation((rv == r).sum())[:NS]] for r in range(4)]))
def work(k):
    pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); VX = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r')
    H = np.zeros((2, NC, 98, NB), np.float32); N = np.zeros((NC, 99), np.int64); r_ = np.random.RandomState(k)
    for s in idx[k::NP]:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in COLS]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in COLS]).astype(np.float64)
        x16 = np.asarray(VX[s]); pxc = [(x16[1:, 0:22] != x16[:-1, 0:22]).any(1), (x16[1:, 52:74] != x16[:-1, 52:74]).any(1)]
        P = ndtr(z) * 99.0; B = np.clip(np.floor(P), 0, 98).astype(np.int16); dP = P[1:] - P[:-1]
        for j in range(NC):
            ok = (B[1:, j] == B[:-1, j]) & (dP[:, j] != 0) & ~pxc[j // 22]
            if ok.sum() < 2 * MINE: continue
            l = np.log(np.abs(dP[ok, j])); b = B[1:, j][ok]; cnt = np.bincount(b, minlength=99); N[j] += cnt
            for gap in (1, 2):
                for bb in np.flatnonzero((cnt[:-gap] >= MINE) & (cnt[gap:] >= MINE)):
                    l1 = l[b == bb]; l2 = l[b == bb + gap]
                    if len(l1) > MAXE: l1 = l1[r_.permutation(len(l1))[:MAXE]]
                    if len(l2) > MAXE: l2 = l2[r_.permutation(len(l2))[:MAXE]]
                    d = (l1[:, None] - l2[None, :]).ravel(); q = np.floor((d - LO) / ST).astype(np.int64); q = q[(q >= 0) & (q < NB)]
                    H[gap - 1, j, bb] += np.bincount(q, minlength=NB) * (1.0 / np.sqrt(len(d)))          # each (sequence, pair) gets weight ~sqrt(n pairs)
    return H, N
if __name__ == '__main__':
    t0 = time.time()
    with Pool(NP) as p: res = p.map(work, range(NP))
    H = res[0][0]
    for r in res[1:]: H += r[0]
    H_=H; N = sum(r[1] for r in res); print('pass done', round(time.time() - t0), 's', flush=True)
    ker = np.array([1, 2, 3, 2, 1], np.float32); shift = np.full((2, NC, 98), np.nan); conf = np.zeros((2, NC, 98)); ratio = np.zeros((2, NC, 98))
    for g in range(2):
        for j in range(NC):
            for b in range(98 - g):
                h = H[g, j, b]
                if h.sum() <= 0: continue
                hs = np.convolve(h, ker, 'same'); m = int(hs.argmax()); lo, hi = max(0, m - 4), min(NB, m + 5); w = h[lo:hi]
                shift[g, j, b] = LO + ST * ((np.arange(lo, hi) * w).sum() / w.sum() + 0.5); conf[g, j, b] = w.sum() / h.sum()
                h2 = hs.copy(); h2[max(0, m - 40):m + 41] = 0; ratio[g, j, b] = hs[m] / max(h2.max(), 1e-9)
    np.savez('/workspace/cx/qt/slopes_raw.npz', shift=shift, conf=conf, ratio=ratio, N=N, cols=np.array(COLS))
    np.set_printoptions(linewidth=250, precision=3, suppress=True)
    for j in (0, 4, 3, 11, 22): print('col', COLS[j], 'events per bin (every 7th):', N[j, ::7]); print('   shift bins 0..5:', shift[0, j, :6], ' ... 92..97:', shift[0, j, 92:]); print('   peak/second-peak ratio bins 0..5:', ratio[0, j, :6], ' ... 92..97:', ratio[0, j, 92:])
    ok = np.isfinite(shift[0]); print('gap-1 pairs with estimate:', ok.sum(), 'of', NC * 98, '| peak ratio quantiles 10/50/90%:', np.quantile(ratio[0][ok], [.1, .5, .9]), '| pairs with ratio < 1.5:', (ratio[0][ok] < 1.5).sum())
    c = shift[0][:, :-1] + shift[0][:, 1:] - shift[1][:, :97]; okc = np.isfinite(c); print('closure check (gap1[b] + gap1[b+1] - gap2[b]): |.| < 1e-3 in %.3f of %d triples; median |.| %.2e' % ((np.abs(c[okc]) < 1e-3).mean(), okc.sum(), np.median(np.abs(c[okc]))))
