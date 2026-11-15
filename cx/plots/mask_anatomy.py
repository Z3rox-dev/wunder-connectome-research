"""What does the validation scoring mask select? P(scored) by regime, position, rows since last i0 quote change, run structure."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); UV = np.load(D + 'valid_unit.npy')
reg = np.argmin(np.abs(UV[:, None] - np.array((0.125, 0.241, 0.469, 0.657))[None]), 1)
print('overall scored share (steps>=99):', round(VM[:, 99:].mean(), 4))
print('by regime:', [round(VM[reg == r, 99:].mean(), 4) for r in range(4)])
pos = [round(VM[:, a:b].mean(), 4) for a, b in ((99, 2000), (2000, 6000), (6000, 10000), (10000, 15000), (15000, 20000))]; print('by position 99-2k,2-6k,6-10k,10-15k,15-20k:', pos)
per_seq = VM[:, 99:].mean(1); print('per-sequence scored share quantiles 0/10/50/90/100%:', np.round(np.percentile(per_seq, [0, 10, 50, 90, 100]), 4))
S, R, RUN = [], [], []
for g in range(0, 1873, 4):
    x = np.asarray(VX[g, :, 110], dtype=np.float32); ev = x < -5; last = np.maximum.accumulate(np.where(ev, np.arange(L), -10 ** 6)); since = np.arange(L) - last
    m = VM[g]; S.append(since[99:]); R.append(m[99:])
    d = np.diff(np.r_[0, m.astype(int), 0]); starts = np.flatnonzero(d == 1); ends = np.flatnonzero(d == -1); RUN += list(ends - starts)
S = np.concatenate(S); R = np.concatenate(R)
for lo, hi in ((0, 1), (1, 3), (3, 11), (11, 51), (51, 201), (201, 10 ** 9)):
    k = (S >= lo) & (S < hi); print(f'  rows since quote change {lo}-{hi - 1 if hi < 10**9 else "inf"}: share of rows {k.mean():.3f}  P(scored) {R[k].mean():.4f}')
RUN = np.array(RUN); print('scored runs: count', len(RUN), '| length quantiles 50/90/99%:', np.percentile(RUN, [50, 90, 99]), '| share of runs of length 1:', round((RUN == 1).mean(), 3))
