"""WorldLOB6 activity clock: chg = max |x_t - x_{t-1}| over the 104 book columns > 1e-6.  Training reads fp16 arrays, the site passes float32 parquet rows.
How often do the two disagree, and where?   usage: chgmis.py NSEQ"""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); os.chdir('/workspace/cx')
import pyarrow.parquet as pq
from utils import FEATURE_COLUMNS
D = '/workspace/cx/data/'; UN = np.array([.125, .241, .469, .657]); U = np.load(D + 'valid_unit.npy'); RV = np.argmin(np.abs(U[:, None] - UN[None]), 1)
X16 = np.load(D + 'valid_x.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); PF = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V2 = np.sort(vp[936:]); NS = int(sys.argv[1]); rs = np.random.RandomState(3)
def flags(x, tol=1e-6):
    c = np.zeros(len(x), bool); c[1:] = np.abs(x[1:, :104] - x[:-1, :104]).max(1) > tol; return c
for r in range(4):
    seqs = rs.choice([s for s in V2 if RV[s] == r], NS, replace=False); A = []; B = []; C = []; MM = []; AGE = []; RUN = []
    for s in seqs:
        t = PF.read_row_group(int(s), use_threads=False); x32 = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32); x16 = np.asarray(X16[s]).astype(np.float32)
        assert np.abs(x32.astype(np.float16).astype(np.float32) - x16).max() == 0, 'fp16 array is not the rounded parquet'
        a = flags(x32); b = flags(x16); A.append(a); B.append(b); MM.append(np.asarray(M[s])); C.append(flags(x32, 2e-3))
        ev = x16[:, 110] < -5; pos = np.arange(len(ev)); last = np.maximum.accumulate(np.where(ev, pos, -1)); AGE.append(np.where(last >= 0, pos - last, 99999))
        d = a & ~b; run = np.zeros(len(d), np.int32)      # length of the current stretch of consecutive mismatching rows
        for i in range(1, len(d)): run[i] = run[i - 1] + 1 if d[i] else 0
        RUN.append(run)
    a = np.concatenate(A); b = np.concatenate(B); m = np.concatenate(MM); age = np.concatenate(AGE); run = np.concatenate(RUN); d = a & ~b
    print(f'r{r}: rows {len(a)}; activity flag: float32 {a.mean():.4f}  fp16 {b.mean():.4f};  float32 says "changed", fp16 says "unchanged": {d.mean():.4f} of all rows ({d[m].mean():.4f} of scored rows); the opposite {(b & ~a).mean():.5f}')
    print('     by rows since the last i0 quote change: ' + '  '.join(f'{lab} {d[(age >= lo) & (age < hi)].mean():.4f}' for lab, lo, hi in (('0-20', 0, 20), ('20-100', 20, 100), ('100-300', 100, 300), ('300-1k', 300, 1000), ('>=1k', 1000, 10 ** 9))))
    print(f'     share of fp16-"unchanged" rows that float32 calls changed: {d.sum() / max((~b).sum(), 1):.3f};  longest stretch of consecutive mismatching rows: {run.max()};  rows inside stretches >= 5: {(run >= 5).mean():.4f}')
