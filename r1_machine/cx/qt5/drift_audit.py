"""11-11: which raw columns drift between the train period and the valid period?  Per regime: per-sequence mean of each of the 112 columns (rows 100::20), train sample vs valid sample;
shift = (mean_valid - mean_train) / sd of the per-sequence means in train  (how many 'sequence sd' the whole period moved).  Also the last train quartile vs the first (drift inside train)."""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
from common import *
X, Y = load('train'); VX, VY = load('valid'); UN = np.array([.125, .241, .469, .657]); rs = np.random.RandomState(0)
RT = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1); RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
def sm(XX, idx): return np.stack([np.asarray(XX[i])[100::20].astype(np.float32).mean(0) for i in idx])
grp = [('i0 px', 0, 22), ('i0 vol', 22, 44), ('i0 trd', 44, 52), ('i1 px', 52, 74), ('i1 vol', 74, 96), ('i1 trd', 96, 104), ('extra', 104, 112)]
for k in range(4):
    tk = np.flatnonzero(RT == k); vk = np.flatnonzero(RV == k); a = sm(X, np.sort(rs.choice(tk, 160, replace=False))); b = sm(VX, np.sort(rs.choice(vk, 160, replace=False)))
    q1 = sm(X, np.sort(rs.choice(tk[:len(tk) // 4], 80, replace=False))); q4 = sm(X, np.sort(rs.choice(tk[-len(tk) // 4:], 80, replace=False)))
    sd = a.std(0) + 1e-6; z = (b.mean(0) - a.mean(0)) / sd; zi = (q4.mean(0) - q1.mean(0)) / sd
    print(f'--- r{k}: |shift| train->valid per group (mean, max, argmax col) | inside train (last quartile - first)')
    for nm, lo, hi in grp:
        print(f'   {nm:7s} mean |z| {np.abs(z[lo:hi]).mean():.2f}  max {np.abs(z[lo:hi]).max():.2f} (col {lo + int(np.abs(z[lo:hi]).argmax())})   | inside train mean |z| {np.abs(zi[lo:hi]).mean():.2f} max {np.abs(zi[lo:hi]).max():.2f}')
    top = np.argsort(-np.abs(z))[:8]; print('   top columns:', ' '.join(f'{c}:{z[c]:+.2f}' for c in top))
