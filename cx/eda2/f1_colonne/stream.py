import sys; sys.path.insert(0,'.'); from load import *
import numpy as np
rs=np.random.RandomState(9); ids=np.concatenate([rs.choice(np.flatnonzero(REG==r),5,replace=False) for r in range(4)])
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(12) as ex: D=list(ex.map(rd,ids))
for r in range(4):
    out=[]
    for (X,Y,M),g in zip(D,ids):
        if REG[g]!=r: continue
        def ch(a,b): return np.r_[False,(np.abs(np.diff(X[:,a:b],axis=0))>0).any(1)]
        i0p=ch(0,22); i0v=ch(22,44); i0t=X[:,109]<-5; i1p=ch(52,74); i1v=ch(74,96); i1t=ch(100,104)
        i0=i0p|i0t; i1=i1p|i1v
        out.append([i0v.mean(), i1v.mean(), (i0v&i1v).mean(), (~i0v&~i1v).mean(), (i0p&i1p).mean(), i0p.mean()*i1p.mean(), (i0v&~i1v).mean(), (~i0v&i1v).mean()])
    o=np.mean(out,0)
    print(f'reg {r}: i0 vol chg {o[0]:.3f} | i1 vol chg {o[1]:.3f} | both {o[2]:.3f} | neither {o[3]:.3f} | only i0 {o[6]:.3f} only i1 {o[7]:.3f} | i0px&i1px {o[4]:.4f} vs indep {o[5]:.4f}')
