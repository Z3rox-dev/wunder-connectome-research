"""Data-defined mirror: compare bid vs ask column distributions (i0, i1), trades cols, a-cols; candidate map ask_k <-> -bid_k (prices), vol swap."""
import numpy as np, sys
sys.path.insert(0,'/workspace/cx'); from common import *
X,Y=load('valid'); idx=np.random.default_rng(0).choice(X.shape[0],150,replace=False)
x=np.concatenate([np.asarray(X[i][99::5],np.float32) for i in np.sort(idx)])
q=lambda v: np.percentile(v,[1,10,50,90,99])
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for base in (0,52):
    print('== instrument',base//52)
    for k in (0,1,5,10):
        b,a=x[:,base+k],x[:,base+11+k]
        print(f' px L{k}: bid m{b.mean():+.3f} s{b.std():.3f} q{q(b)} | ask m{a.mean():+.3f} s{a.std():.3f} q{q(a)} | corr {np.corrcoef(a,b)[0,1]:+.3f}')
    for k in (0,1,5,10):
        b,a=x[:,base+22+k],x[:,base+33+k]
        print(f' vol L{k}: bid m{b.mean():+.3f} s{b.std():.3f} q{q(b)} | ask m{a.mean():+.3f} s{a.std():.3f} q{q(a)}')
    t=x[:,base+44:base+52]; print(' trades mean',t.mean(0),'std',t.std(0))
    print(' trades corr\n',np.corrcoef(t.T))
a=x[:,104:112]; print('a-cols mean',a.mean(0),'std',a.std(0))
# changes of px columns
for base in (0,):
    d=np.diff(x[:,base:base+22],axis=0); print('frac rows bid L0 changes',(d[:,0]!=0).mean(),'ask L0',(d[:,11]!=0).mean())
