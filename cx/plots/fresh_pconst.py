"""Assume P (future reference price) constant across an a6 event: implied dA=-dt0, dB=dt1. Which events break 'clean' moves? relation to i0 trade columns."""
import numpy as np
from collections import Counter
D='/workspace/cx/data/'
X=np.load(D+'valid_x.npy',mmap_mode='r'); Y=np.load(D+'valid_y.npy',mmap_mode='r'); U=np.load(D+'valid_unit.npy')
ids=np.flatnonzero(np.abs(U-.657)<.01)[:60]
C=Counter(); CT=Counter()
for s in ids:
    x=np.asarray(X[s],np.float32); y=np.round(np.asarray(Y[s])/U[s]).astype(int)
    ev=np.flatnonzero(x[:,110]<-5); ev=ev[ev>=1]
    tr=np.zeros(len(x),bool); tr[1:]=np.any(x[1:,44:52]!=x[:-1,44:52],1)
    for e in ev:
        a,b=y[e-1],y[e]
        touch_a = max(a)<=0; touch_b=max(b)<=0
        dA=-(b[0]-a[0]); dB=b[1]-a[1]
        key=(dA,dB) if touch_a and touch_b else ('run',)
        C[key]+=1; CT[(key,bool(tr[e]))]+=1
tot=sum(C.values())
for k,v in C.most_common(14):
    t1=CT[(k,True)]; print(k, v, f'{v/tot:.4f}', 'frac with trade-col change on row', f'{t1/v:.3f}')
