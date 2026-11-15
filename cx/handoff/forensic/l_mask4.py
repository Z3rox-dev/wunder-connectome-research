import numpy as np, sys
sys.path.insert(0,'/workspace/cx')
D='/workspace/cx/data/'
VM=np.load(D+'valid_m.npy',mmap_mode='r'); VX=np.load(D+'valid_x.npy',mmap_mode='r'); PM=np.load(D+'valid_pm_fromv2.npy',mmap_mode='r')
U=np.load(D+'valid_unit.npy'); R=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
from common import splits
v1=set(splits()['v1'].tolist())
B=[0,1,2,3,5,10,20,50,100,500,10**9]
for r in range(4):
    nx_all=[];m_all=[];p_all=[]
    for s in [s for s in np.flatnonzero(R==r) if s in v1][:120]:
        m=np.asarray(VM[s]); x=np.asarray(VX[s,:,110],np.float32); ev=x<-5
        idx=np.flatnonzero(ev); t=np.arange(20000)
        k=np.searchsorted(idx,t,side='right'); nxt=np.where(k<len(idx),idx[np.minimum(k,len(idx)-1)],10**8)-t
        sel=t>=99; nx_all.append(nxt[sel]); m_all.append(m[sel]); p_all.append(np.asarray(PM[s],np.float32)[sel])
    nx=np.concatenate(nx_all); m=np.concatenate(m_all); pm=np.concatenate(p_all)
    bn=np.digitize(nx,B)-1
    print('regime',r,'density %.3f mean pm %.3f'%(m.mean(),pm.mean()))
    for lo,hi in [(0.05,.15),(.15,.3),(.3,.5),(.5,.8)]:
        c=(pm>=lo)&(pm<hi)
        print('  pm[%.2f,%.2f) n %7d P(m)=%.3f | by next:'%(lo,hi,c.sum(),m[c].mean()), ' '.join('%s:%.3f'%(B[j],m[c&(bn==j)].mean()) for j in range(len(B)-1) if (c&(bn==j)).sum()>200))
