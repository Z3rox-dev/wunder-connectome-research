"""order-book trace (float32 parquet, exact decode): print rows of one sequence.  usage: ob0.py SEQ START N"""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); os.chdir('/workspace/cx')
import pyarrow.parquet as pq
from utils import FEATURE_COLUMNS
from mirror import Mirror
D = '/workspace/cx/data/'; UN = np.array([.125, .241, .469, .657]); U = np.load(D + 'valid_unit.npy'); RV = np.argmin(np.abs(U[:, None] - UN[None]), 1)
def load(s):
    PF = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); t = PF.read_row_group(int(s), use_threads=False)
    return np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float64)
def decode(x, r, MR):
    L = len(x); mb, ma = MR.dec_px(x[:, :22], r); eb = mb[:, 0]; ea = ma[:, 0]
    echo = np.where(np.abs(eb - np.round(eb)) <= np.abs(ea - np.round(ea)), np.round(eb), np.round(ea)).astype(np.int64); echo[0] = 0
    db = np.round(-mb[:, 1:]).astype(np.int64); da = np.round(-ma[:, 1:]).astype(np.int64)          # distances of the 10 levels from the mid, half ticks
    dbid2 = np.zeros(L, np.int64); dask2 = np.zeros(L, np.int64); dbid2[1:] = echo[1:] - (db[1:, 0] - db[:-1, 0]); dask2[1:] = echo[1:] + (da[1:, 0] - da[:-1, 0])
    s0 = (db[0, 0] + da[0, 0]) // 2; bid = np.cumsum(dbid2 // 2); ask = s0 + np.cumsum(dask2 // 2)      # ticks, bid starts at 0
    mid2 = bid + ask                                                                                      # mid in half ticks
    pb = (mid2[:, None] - db) // 2; pa = (mid2[:, None] + da) // 2                                         # absolute price of every level, ticks
    vb = MR.dec_vol(x[:, 22:33], r, 0); va = MR.dec_vol(x[:, 33:44], r, 1); tv = MR.dec_dv(x[:, 48:52], r); tp = MR.dec_dp(x[:, 44:48], r)
    return dict(bid=bid, ask=ask, pb=pb, pa=pa, vb=vb[:, 1:], va=va[:, 1:], eb=vb[:, 0], ea=va[:, 0], buy=tv[:, 0], sell=tv[:, 2], tp=tp, odd=((dbid2 % 2 != 0) | (dask2 % 2 != 0)))
def gaps(x, r):
    mp = np.load(f'/workspace/cx/qt4/dt_map_r{r}.npz'); zk = mp['z'].astype(np.float64); dk = mp['dt']; ok = np.isfinite(dk); zk = zk[ok]; dk = dk[ok]; a0 = x[:, 104]
    j = np.clip(np.searchsorted(zk, a0), 1, len(zk) - 1); j = np.where(np.abs(zk[j - 1] - a0) < np.abs(zk[j] - a0), j - 1, j); dt = np.round(dk[j]); dt[a0 > zk[-1] + 1e-3] = -1; return dt
if __name__ == '__main__':
    s = int(sys.argv[1]); t0 = int(sys.argv[2]); n = int(sys.argv[3]); r = int(RV[s]); MR = Mirror(); x = load(s); d = decode(x, r, MR); g = gaps(x, r)
    Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); y = np.asarray(Y[s]).astype(np.float64) / UN[r]; m = np.asarray(M[s])
    print(f'seq {s} regime r{r}; parity failures {d["odd"].mean():.4f}; integer share of L1 volumes {np.mean(np.abs(d["vb"][:, 0] - np.round(d["vb"][:, 0])) < .02):.4f}')
    print('  row    gap   bid  ask | bid vols L1 L2 L3          | ask vols L1 L2 L3          |  buy  sell | qc tr sc |  t0  t1')
    for t in range(t0, t0 + n):
        print(f'{t:6d} {g[t]:6.0f} {d["bid"][t]:5d} {d["ask"][t]:4d} | ' + ' '.join(f'{v:8.0f}' for v in d['vb'][t, :3]) + ' | ' + ' '.join(f'{v:8.0f}' for v in d['va'][t, :3]) + f' | {d["buy"][t]:5.0f} {d["sell"][t]:5.0f} | {int(x[t, 110] < -5)}  {int(x[t, 109] < -5)}  {int(m[t])} | {y[t, 0]:4.0f} {y[t, 1]:3.0f}')
