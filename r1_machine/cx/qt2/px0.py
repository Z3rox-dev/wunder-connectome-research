"""Exploration of the price block (cols 0-21 i0, 52-73 i1) in fp32: discreteness, event sizes in p = Phi(z)*99, echo structure."""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); np.set_printoptions(linewidth=250, precision=4, suppress=True)
C0 = int(sys.argv[1]) if len(sys.argv) > 1 else 0
for r in range(4):
    for s in np.flatnonzero(rv == r)[:2]:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(C0, C0 + 22)]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(C0, C0 + 22)]).astype(np.float64)
        P = ndtr(z) * 99; d = P[1:] - P[:-1]; ch = (d != 0); ev = ch.any(1)
        print(f'r{r} seq {s}: rows with change {ev.mean():.3f} | cols changed per event: mean {ch[ev].sum(1).mean():.1f} quantiles {np.quantile(ch[ev].sum(1), [.05, .5, .95])} | unique values per col {[len(np.unique(z[:, j])) for j in range(22)]}')
        print('   z range per col min', z.min(0)[:11], '\n   max', z.max(0)[:11]); print('   bins visited per col', [len(np.unique(np.floor(P[:, j]))) for j in range(22)])
        ad = np.abs(d[ev]); print('   |dP| per event quantiles 10/50/90 (cols 0..5):', np.quantile(ad[:, :6], [.1, .5, .9], axis=0).T.round(4).tolist())
        same_bin = (np.floor(P[1:]) == np.floor(P[:-1]))[ev]; print('   events with all 22 cols in the same bin:', same_bin.all(1).mean().round(3), '| all of cols 0-10:', same_bin[:, :11].all(1).mean().round(3), '| mean share of cols staying in bin', same_bin.mean().round(3))
        # echo: is row t+1 equal to row t-1 after an event?
        e = np.flatnonzero(ev)[:-2]; back = (np.abs(P[e + 2] - P[e]).max(1) < 1e-9).mean(); print('   state two rows later equals state before the event:', back.round(3), '| distinct full states:', len(np.unique(z.round(5), axis=0)))
