import numpy as np
D='/workspace/cx/data/'
VM=np.load(D+'valid_m.npy',mmap_mode='r'); VX=np.load(D+'valid_x.npy',mmap_mode='r'); VY=np.load(D+'valid_y.npy',mmap_mode='r')
U=np.load(D+'valid_unit.npy'); R=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
tot={'start_ev':0,'end_next_ev':0,'starts':0,'start_trade':0,'start_i1':0,'end_ev':0,'start_ychg':0,'end_ychg':0}
for s in np.flatnonzero(R==3)[:40]:
    m=np.asarray(VM[s]).astype(int); x=np.asarray(VX[s],np.float32); y=np.asarray(VY[s])
    ev=x[:,110]<-5; tr=x[:,109]<-5; dx=np.r_[np.zeros((1,112)),np.diff(x,axis=0)]; i1=(dx[:,52:96]!=0).any(1)
    yc=np.r_[False,(np.diff(y,axis=0)!=0).any(1)]
    d=np.diff(np.r_[0,m,0]); st=np.flatnonzero(d==1); en=np.flatnonzero(d==-1)  # en = first unscored row after run
    st=st[st>99]; en=en[(en>99)&(en<20000)]
    tot['starts']+=len(st); tot['start_ev']+=ev[st].sum(); tot['start_trade']+=tr[st].sum(); tot['start_i1']+=i1[st].sum(); tot['end_ev']+=ev[en].sum(); tot['start_ychg']+=yc[st].sum(); tot['end_ychg']+=yc[en].sum()
print(tot)
s=np.flatnonzero(R==3)[0]; m=np.asarray(VM[s]).astype(int); x=np.asarray(VX[s],np.float32); y=np.asarray(VY[s])
ev=(x[:,110]<-5).astype(int); tr=(x[:,109]<-5).astype(int)
for t in range(400,520): print(t,m[t],ev[t],tr[t],'%.3f'%x[t,104],'%.2f %.2f'%tuple(y[t]), ' '.join('%.2f'%v for v in x[t,0:4]))
