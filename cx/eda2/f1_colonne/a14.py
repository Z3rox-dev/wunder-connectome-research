import sys; sys.path.insert(0,'.'); from load import *
import numpy as np
rs=np.random.RandomState(2); ids=np.concatenate([rs.choice(np.flatnonzero(REG==r),2,replace=False) for r in range(4)])
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(8) as ex: D=list(ex.map(rd,ids))
def r2(y,F):
    F=np.c_[np.ones(len(y)),F]; b=np.linalg.lstsq(F,y,rcond=None)[0]; e=y-F@b; return 1-e.var()/y.var(), b
for j in (1,2,3,4):
    res=[]
    for X,Y,M in D:
        a=X[:,104:112]; ok=(np.abs(a[1:,j])<5)&(np.abs(a[:-1,j])<5)&(np.abs(a[1:,0])<5)
        y=a[1:,j][ok]; lag=a[:-1,j][ok]; a0=a[1:,0][ok]
        res.append([r2(y,np.c_[lag])[0], r2(y,np.c_[lag,a0])[0], r2(y,np.c_[a0])[0], r2(y,np.c_[lag,a0,a0**2,np.exp(a0)])[0]])
    print(f'a{j}: R2 lag-only {np.mean([r[0] for r in res]):.3f}  lag+a0 {np.mean([r[1] for r in res]):.3f}  a0-only {np.mean([r[2] for r in res]):.3f}  lag+a0 nonlin {np.mean([r[3] for r in res]):.3f}')
# a4 vs a0 and a2
res=[]
for X,Y,M in D:
    a=X[:,104:112]; ok=(np.abs(a[:,[0,2,3,4]])<5).all(1); res.append([r2(a[ok,4],a[ok][:,[0,2,3]])[0]])
print('a4 ~ a0+a2+a3 R2', np.mean(res))
# a1: relation with a7 and a0
res=[]
for X,Y,M in D:
    a=X[:,104:112]; ok=(np.abs(a[:,[0,1]])<5).all(1)&(a[:,7]>-5)
    res.append([r2(a[ok,1],a[ok][:,[0,7]])[0], r2(a[1:][ok[1:],1],np.c_[a[:-1][ok[1:],1]])[0]])
print('a1 ~ a0+a7 R2 %.3f ; a1 lag R2 %.3f'%tuple(np.mean(res,0)))
