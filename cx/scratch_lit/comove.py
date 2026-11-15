"""i0~i1 co-movement with the LINEAR direction decoder (dir_w) applied to both price blocks (majority-sign decoder is at chance)."""
import sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/eda2/f5_regola')
from path import reg, X
DW = np.load('/workspace/cx/eda2/f4_prevedibilita/dir_w.npy')
L = 20000
def dmid(x, cols, g, evmask):
    d = np.zeros(len(x)); dx = np.diff(x[:, cols], axis=0, prepend=x[:1, cols])
    d[evmask] = np.c_[dx[evmask], np.ones(evmask.sum())] @ DW[g, 1]; return d
def one(s):
    g = reg[s]; x = np.asarray(X[s], np.float32)
    ev0 = np.zeros(L, bool); ev0[1:] = x[1:, 110] < -5
    ev1 = np.zeros(L, bool); ev1[1:] = np.abs(np.diff(x[:, 52:74], axis=0)).sum(1) > 1e-3
    d0 = dmid(x, slice(0, 22), g, ev0); d1 = dmid(x, slice(52, 74), g, ev1)
    c0, c1 = np.cumsum(d0), np.cumsum(d1)
    r = {}
    for w in (5, 20, 100, 500, 2000):
        nb = L // w; i = np.arange(nb) * w
        a0 = c0[i + w - 1] - c0[i]; a1 = c1[i + w - 1] - c1[i]
        r[('same', w)] = np.corrcoef(a0, a1)[0, 1] if a0.std() > 0 and a1.std() > 0 else np.nan
        # i1 block LEADS i0 next block
        r[('lead', w)] = np.corrcoef(a0[1:], a1[:-1])[0, 1] if a0.std() > 0 and a1.std() > 0 else np.nan
    return g, r
if __name__ == '__main__':
    seqs = np.arange(len(reg))
    with Pool(24) as p: res = p.map(one, seqs, chunksize=8)
    G = np.array([o[0] for o in res])
    for g in range(4):
        print(f'regime {g} (n={np.sum(G==g)}):')
        for kind in ('same', 'lead'):
            print('   ' + kind + ' ' + ' '.join(f'w{w}: {np.nanmean([o[1][(kind,w)] for o in res if o[0]==g]):+.3f}±{np.nanstd([o[1][(kind,w)] for o in res if o[0]==g]):.3f}' for w in (5, 20, 100, 500, 2000)))
