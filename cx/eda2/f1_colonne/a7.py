import sys; sys.path.insert(0,'.'); from load import *
import numpy as np; from scipy.stats import spearmanr
rs=np.random.RandomState(1); ids=np.concatenate([rs.choice(np.flatnonzero(REG==r),3,replace=False) for r in range(4)])
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(12) as ex: D=list(ex.map(rd,ids))
grp={'i0p':(0,22),'i0v':(22,44),'i0dp':(44,48),'i0dv':(48,52),'i1p':(52,74),'i1v':(74,96),'i1dp':(96,100),'i1dv':(100,104)}
inc=[];C={k:[] for k in grp}; ev6=[];ev5=[];sent=[]
for X,Y,M in D:
    a=X[:,111]; s=a<-5; ok=np.r_[False,(~s[1:])&(~s[:-1])]
    d=np.r_[0,np.diff(a)]; inc.append(np.where(ok, np.sign(np.round(d,5)), 9))
    for k,(lo,hi) in grp.items(): C[k].append(np.r_[False,(np.abs(np.diff(X[:,lo:hi],axis=0))>0).any(1)])
    ev6.append(X[:,110]<-5); ev5.append(X[:,109]<-5); sent.append(s)
inc=np.concatenate(inc); C={k:np.concatenate(v) for k,v in C.items()}; ev6=np.concatenate(ev6); ev5=np.concatenate(ev5); sent=np.concatenate(sent)
print('a7 step distribution on consecutive non-sentinel rows: up %.3f same %.3f down %.3f'%((inc==1).mean()/(inc!=9).mean(),(inc==0).mean()/(inc!=9).mean(),(inc==-1).mean()/(inc!=9).mean()))
for nm,e in [('a6 ev (i0 quote chg)',ev6),('a5 ev (i0 trade)',ev5)]+[(k,v) for k,v in C.items()]:
    m=inc!=9; print(f'{nm:22s} P(a7 up|ev) {(inc[m&e]==1).mean():.3f}  P(a7 up|no ev) {(inc[m&~e]==1).mean():.3f}   P(a7 sentinel|ev) {sent[e].mean():.3f}')
# grid timers c
for j in (5,6):
  for c in [3,4,5,6,8]:
    out=[]
    for X,Y,M in D:
      s=X[:,104+j]<-5; idx=np.arange(len(s)); last=np.maximum.accumulate(np.where(s,idx,-1)); ok=(~s)&(last>=0)
      cs=np.cumsum(np.exp(c*X[:,104])); v=cs-cs[np.maximum(last,0)]; out.append(spearmanr(X[ok,104+j],v[ok])[0])
    print(f'a{j} c={c} spearman {np.mean(out):.4f} min {np.min(out):.4f}')
