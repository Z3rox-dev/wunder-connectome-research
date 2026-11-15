import sys; sys.path.insert(0,'.'); from load import *
import numpy as np; np.set_printoptions(linewidth=220,precision=3,suppress=True)
rs=np.random.RandomState(0); ids=np.concatenate([rs.choice(np.flatnonzero(REG==r),6,replace=False) for r in range(4)])
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(12) as ex: D=list(ex.map(rd,ids))
grp={'i0p':(0,22),'i0v':(22,44),'i0dp':(44,48),'i0dv':(48,52),'i1p':(52,74),'i1v':(74,96),'i1dp':(96,100),'i1dv':(100,104)}
for r in range(4):
  rows=[]
  for (X,Y,M),g in zip(D,ids):
    if REG[g]!=r: continue
    ch={k:np.r_[False,(np.abs(np.diff(X[:,a:b],axis=0))>0).any(1)] for k,(a,b) in grp.items()}
    S=X[:,104:112]<-5; A=X[:,104:112]; dA=np.r_[np.zeros((1,8)),np.diff(A,axis=0)]!=0
    rows.append((ch,S,A,dA,X))
  print('=== regime',r)
  C={k:np.concatenate([x[0][k] for x in rows]) for k in grp}; S=np.concatenate([x[1] for x in rows]); dA=np.concatenate([x[3] for x in rows]); A=np.concatenate([x[2] for x in rows])
  print('  block change rate:', {k:round(v.mean(),3) for k,v in C.items()})
  print('  a-col change rate:', dA.mean(0).round(3), ' sentinel rate', S.mean(0).round(3))
  for j in (5,6,7):
    s=S[:,j]; print(f'  a{j} sentinel: P(block chg | sent) ', {k:round(C[k][s].mean(),2) for k in grp}, ' P(sent|blk chg)', {k:round(s[C[k]].mean(),2) for k in grp})
  # does a timer stay constant? correlate "a5 unchanged (non-sent rows)" with a0
  for j in (5,6):
    ok=~S[:,j]&np.r_[False,~S[:-1,j]]
    print(f'  a{j} unchanged frac on non-sent rows {(~dA[ok,j]).mean():.3f}; mean a0 when unchanged {A[ok&~dA[:,j],0].mean():.3f} vs changed {A[ok&dA[:,j],0].mean():.3f}; a5/a6 increase frac when changed {(np.r_[0,np.diff(A[:,j])][ok&dA[:,j]]>0).mean():.3f}')
  print('  corr among a0..a7 (non-sent rows):'); ok=~S.any(1); print(np.corrcoef(A[ok].T).round(2))
