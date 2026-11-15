import sys; sys.path.insert(0,'.'); from load import *
import numpy as np; from scipy.stats import spearmanr
rs=np.random.RandomState(9); ids=np.concatenate([rs.choice(np.flatnonzero(REG==r),4,replace=False) for r in range(4)])
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(12) as ex: D=list(ex.map(rd,ids))
for (X,Y,M),g in zip(D,ids):
    dv=np.abs(np.diff(X[:,22:44],axis=0)); n=(dv>0).sum(1); dmax=dv.max(1)
    quiet=(X[1:,110]>-5)&(X[1:,109]>-5)
    a0=X[1:,104]
    # number of changed volume columns: 1-sparse after unmix unknown; raw: how many columns change at once
    print(f'reg {REG[g]} seq {g}: raw i0 vol cols changed per row (quiet rows) median {np.median(n[quiet]):.0f}, P(all 22 change) {(n[quiet]==22).mean():.2f}, P(none) {(n[quiet]==0).mean():.3f}; spearman(|dvol|max, a0) {spearmanr(dmax[quiet],a0[quiet])[0]:+.3f}; i1 vol same {np.median((np.abs(np.diff(X[:,74:96],axis=0))>0).sum(1)):.0f}')
