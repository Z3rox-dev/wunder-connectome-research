import sys; sys.path.insert(0,'.'); from load import *
import numpy as np; from scipy.stats import spearmanr
rs=np.random.RandomState(1); ids=np.concatenate([rs.choice(np.flatnonzero(REG==r),3,replace=False) for r in range(4)])
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(12) as ex: D=list(ex.map(rd,ids))
def since(sent):
    idx=np.arange(len(sent)); last=np.maximum.accumulate(np.where(sent,idx,-1)); return idx-last, last
for j in (5,6,7):
  for c in [None,0.5,1.0,1.5,2.0,3.0]:
    out=[]
    for X,Y,M in D:
      s=X[:,104+j]<-5; k,last=since(s); ok=(~s)&(last>=0)
      if c is None: v=k
      else:
        dt=np.exp(c*X[:,104]); cs=np.cumsum(dt); v=cs-cs[np.maximum(last,0)]
      out.append(spearmanr(X[ok,104+j],v[ok])[0])
    print(f'a{j} vs', 'rows since sentinel' if c is None else f'cumsum exp({c}*a0) since sentinel', np.round(np.mean(out),4), np.round(np.min(out),4))
# a7 discrete? map value->k
X,Y,M=D[0]; s=X[:,111]<-5; k,last=since(s); ok=~s&(last>=0)
vals={}
for v,kk in zip(X[ok,111],k[ok]): vals.setdefault(kk,set()).add(round(v,4))
print('a7 values per rows-since (first 12):',[(kk,sorted(vals[kk])[:4]) for kk in sorted(vals)[:12]])
