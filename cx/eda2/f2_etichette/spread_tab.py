"""Decode the current spread per row (book-shape id -> mode of -(t0+t1) on touch rows), then tabulate run rows (t0,t1) by spread."""
import numpy as np, pyarrow.parquet as pq
from collections import Counter, defaultdict
f = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
U = np.load('/workspace/cx/data/valid_unit.npy')
def seq(g):
    t = f.read_row_group(g, columns=[f'i0_p{i}' for i in range(22)] + ['a6', 't0', 't1', 'is_scored']).to_pandas()
    P = t.iloc[:, :22].values; y = np.round(t[['t0', 't1']].values / U[g]).astype(int)
    _, pid = np.unique(P.round(5), axis=0, return_inverse=True); pid = pid.ravel()
    touch = y.max(1) <= 0; sp = np.full(pid.max() + 1, -1)
    for k in range(pid.max() + 1):
        s = -(y[touch & (pid == k)].sum(1))
        if len(s): sp[k] = np.bincount(s).argmax()
    return y, sp[pid], t['a6'].values < -5, t['is_scored'].values, pid, touch
if __name__ == '__main__':
    for u in (0.657, 0.469, 0.241, 0.125):
        ids = np.flatnonzero(np.abs(U - u) < .01)[:40]; tab = defaultdict(Counter); purity = []
        for g in ids:
            y, s, ev, m, pid, touch = seq(g)
            # purity of spread decode on touch rows
            ok = touch & (s >= 0); purity.append(((-(y[ok].sum(1))) == s[ok]).mean())
            for r in np.flatnonzero(~touch)[::2]:
                tab[s[r]][(y[r, 0], y[r, 1])] += 1
        print(f'unit {u}: touch-row spread decode purity {np.mean(purity):.5f}')
        for sp in sorted(tab)[:5]:
            c = tab[sp]; n = sum(c.values())
            print(f'  spread {sp} run rows {n}:', [(k, round(v / n, 3)) for k, v in c.most_common(14)])
