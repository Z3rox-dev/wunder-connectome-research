import numpy as np
D='/workspace/cx/data/'
VM=np.load(D+'valid_m.npy',mmap_mode='r'); VX=np.load(D+'valid_x.npy',mmap_mode='r')
U=np.load(D+'valid_unit.npy'); R=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
B=[0,1,2,3,5,10,20,50,100,200,500,10**9]
for r in range(4):
    nx_all=[];ls_all=[];m_all=[]
    for s in np.flatnonzero(R==r)[:80]:
        m=np.asarray(VM[s]); x=np.asarray(VX[s,:,110],np.float32); ev=x<-5
        idx=np.flatnonzero(ev); t=np.arange(20000)
        k=np.searchsorted(idx,t,side='right'); nxt=np.where(k<len(idx),idx[np.minimum(k,len(idx)-1)],10**8)-t
        last=np.maximum.accumulate(np.where(ev,t,-10**6)); ls=t-last
        sel=t>=99; nx_all.append(nxt[sel]); ls_all.append(ls[sel]); m_all.append(m[sel])
    nx=np.concatenate(nx_all); ls=np.concatenate(ls_all); m=np.concatenate(m_all)
    bn=np.digitize(nx,B)-1; bl=np.digitize(ls,B)-1
    print('regime',r,'density %.3f'%m.mean())
    print('  P(m|rows to next ev): ', ' '.join('%s:%.3f'%(B[j],m[bn==j].mean()) for j in range(len(B)-1) if (bn==j).sum()>100))
    print('  P(m|rows since last): ', ' '.join('%s:%.3f'%(B[j],m[bl==j].mean()) for j in range(len(B)-1) if (bl==j).sum()>100))
    # joint: since last in [20,50) and vary next
    c=(ls>=20)&(ls<50); print('  since in[20,50) P(m|next):', ' '.join('%s:%.3f'%(B[j],m[c&(bn==j)].mean()) for j in range(len(B)-1) if (c&(bn==j)).sum()>100))
