"""Structure of the scored stretches (valid, fp32): run lengths, label constancy inside runs, events at run start / end (i0 quote change = a6 reset, i0 trade = a5 reset,
label change of t0 / t1, price-block change, i1 change), rows before/after.  usage: mseg.py NSEQ"""
import numpy as np, sys, pyarrow.parquet as pq, collections
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); NS = int(sys.argv[1])
for R in range(4):
    runs = []; ev_start = collections.Counter(); ev_end = collections.Counter(); ev_all = collections.Counter(); nrows = 0; const = []
    for s in np.flatnonzero(rv == R)[:NS]:
        t = pf.read_row_group(int(s)); m = t['is_scored'].to_numpy().astype(bool); y = np.column_stack([t['t0'].to_numpy(), t['t1'].to_numpy()])
        X = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(112)])
        a5r = X[:, 109] <= -5.199; a6r = X[:, 110] <= -5.199; lab = np.r_[False, (y[1:] != y[:-1]).any(1)]; l0 = np.r_[False, y[1:, 0] != y[:-1, 0]]; l1 = np.r_[False, y[1:, 1] != y[:-1, 1]]
        pxc = np.r_[False, (X[1:, :22] != X[:-1, :22]).any(1)]; i1c = np.r_[False, (X[1:, 52:104] != X[:-1, 52:104]).any(1)]; volc = np.r_[False, (X[1:, 22:44] != X[:-1, 22:44]).any(1)]
        E = {'a6reset(quote)': a6r, 'a5reset(trade)': a5r, 'label change': lab, 't0 change': l0, 't1 change': l1, 'price block chg': pxc, 'i0 vol chg': volc, 'i1 chg': i1c}
        d = np.diff(np.r_[0, m.astype(int), 0]); st = np.flatnonzero(d == 1); en = np.flatnonzero(d == -1)      # run = [st, en)
        for a, b in zip(st, en):
            runs.append(b - a); const.append(len(np.unique(y[a:b], axis=0)) == 1)
            for k, e in E.items():
                if e[a]: ev_start[k] += 1
                if b < len(m) and e[b]: ev_end[k] += 1
        for k, e in E.items(): ev_all[k] += e[99:].sum()
        nrows += len(m) - 99
    runs = np.array(runs); n = len(runs)
    print(f'=== R{R}: scored runs {n} (rows {runs.sum()}), length quantiles 10/50/90/99% {np.quantile(runs, [.1, .5, .9, .99])}, share of runs with constant labels {np.mean(const):.4f}')
    for k in E: print(f'   {k:18s}: at run START {ev_start[k] / n:.3f} | at first row AFTER run {ev_end[k] / n:.3f} | base rate per row {ev_all[k] / nrows:.3f}')
