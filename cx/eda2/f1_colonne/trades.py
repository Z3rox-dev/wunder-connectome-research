import sys; sys.path.insert(0,'.'); from load import *
import numpy as np; np.set_printoptions(precision=3,suppress=True,linewidth=200)
rs=np.random.RandomState(3); ids=np.concatenate([rs.choice(np.flatnonzero(REG==r),6,replace=False) for r in range(4)])
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(12) as ex: D=list(ex.map(rd,ids))
for inst,(dp,dv,sc) in {'i0':((44,48),(48,52),109),'i1':((96,100),(100,104),None)}.items():
  for r in range(4):
    st=[]
    for (X,Y,M),g in zip(D,ids):
        if REG[g]!=r: continue
        V=np.round(X[:,dv[0]:dv[1]],4); u,inv,c=np.unique(V,axis=0,return_inverse=True,return_counts=True); inv=inv.ravel(); mode=c.argmax(); nd=inv!=mode
        P=np.round(X[:,dp[0]:dp[1]],4); pu,pinv,pc=np.unique(P,axis=0,return_inverse=True,return_counts=True); pinv=pinv.ravel()
        pch=np.r_[False,np.diff(pinv)!=0]
        s5=X[:,109]<-5
        st.append((nd.mean(), c.max()/len(V), len(u), len(pu), pch[~nd].mean(), pch[nd].mean(), s5[nd].mean() if inst=='i0' else np.nan, nd[s5].mean() if inst=='i0' else np.nan, (X[:,110]<-5)[pch&~nd].mean()))
        if r==0 and len(st)==1: print(inst,'dv mode vector',u[mode],'| dp mode', pu[pc.argmax()], 'share %.3f'%(pc.max()/len(P)))
    st=np.array(st); print(inst,'reg',r,'P(dv non-default) %.3f | dv uniq %d dp uniq %d | P(dp chg|dv default) %.3f P(dp chg|dv non-def) %.3f | P(a5 sent|dv nondef) %.3f P(dv nondef|a5 sent) %.3f | P(a6|dp chg & dv default) %.3f'%(st[:,0].mean(),st[:,2].mean(),st[:,3].mean(),st[:,4].mean(),st[:,5].mean(),st[:,6].mean(),st[:,7].mean(),st[:,8].mean()))
