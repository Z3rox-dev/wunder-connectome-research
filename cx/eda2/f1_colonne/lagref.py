import sys; sys.path.insert(0,'.'); from load import *
import numpy as np
rs=np.random.RandomState(3); ids=np.concatenate([rs.choice(np.flatnonzero(REG==r),10,replace=False) for r in range(4)])
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(12) as ex: D=list(ex.map(rd,ids))
print('regime | P(blk chg t+1 | a6 at t, no a6 t+1) | P(blk chg t | no a6 at t,t-1) | P(blk chg | a6) | i1: P(blk chg t+1| i1 chg t, no chg t+1 in i1 vol/trade)?')
for r in range(4):
    A=[];B=[];C=[]
    for (X,Y,M),g in zip(D,ids):
        if REG[g]!=r: continue
        e=X[:,110]<-5; ch=np.r_[False,(np.abs(np.diff(X[:,0:22],axis=0))>0).any(1)]
        A.append(ch[1:][e[:-1]&~e[1:]]); B.append(ch[1:][~e[1:]&~e[:-1]]); C.append(ch[e])
    print(r, '%.4f'%np.concatenate(A).mean(), '%.4f'%np.concatenate(B).mean(), '%.4f'%np.concatenate(C).mean())
# label consistency: at a6 events, does |dy| equal exactly 1 tick for one target
for r in range(4):
    dd=[]
    for (X,Y,M),g in zip(D,ids):
        if REG[g]!=r: continue
        e=np.flatnonzero(X[:,110]<-5); e=e[e>0]; dy=(Y[e]-Y[e-1])/U[g]; dd.append(dy)
    dd=np.concatenate(dd); ch=(np.abs(dd)>1e-3)
    print('reg',r,'at a6 events: P(t0 changes) %.3f P(t1 changes) %.3f P(both) %.3f P(neither) %.3f'%(ch[:,0].mean(),ch[:,1].mean(),(ch.all(1)).mean(),(~ch.any(1)).mean()))
