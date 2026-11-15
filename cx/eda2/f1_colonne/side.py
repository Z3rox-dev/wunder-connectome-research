import sys; sys.path.insert(0,'.'); from load import *
import numpy as np; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score
rs=np.random.RandomState(7); ids=rs.choice(np.flatnonzero(REG==3),24,replace=False)
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(12) as ex: D=list(ex.map(rd,ids))
F=[];L=[];G=[]
for k,(X,Y,M) in enumerate(D):
    tr=np.flatnonzero(X[:,109]<-5); e=np.flatnonzero(X[:,110]<-5)
    for t in tr:
        j=np.searchsorted(e,t)   # next quote change at or after t
        if j>=len(e) or e[j]-t>50 or e[j]==0: continue
        q=e[j]; dy=(Y[q]-Y[q-1])/U[ids[k]]
        # ask moved up: t0 decreases ; bid moved down: t1 decreases
        lab = 1 if dy[0]<-0.5 else (0 if dy[1]<-0.5 else -1)
        if lab<0: continue
        F.append(np.r_[X[t,44:52]]); L.append(lab); G.append(k)
F=np.array(F);L=np.array(L);G=np.array(G); tr_=G%2==0
for nm,cols in [('dv only',slice(4,8)),('dp only',slice(0,4)),('dp+dv',slice(0,8))]:
    m=LogisticRegression(max_iter=2000).fit(F[tr_][:,cols],L[tr_]); print(nm,'AUC next depletion side (ask-up vs bid-down) held-out seqs: %.3f  n=%d'%(roc_auc_score(L[~tr_],m.predict_proba(F[~tr_][:,cols])[:,1]),len(L)))
