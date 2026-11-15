import numpy as np
D='/workspace/cx/data/'
VM=np.load(D+'valid_m.npy',mmap_mode='r'); VX=np.load(D+'valid_x.npy',mmap_mode='r'); VY=np.load(D+'valid_y.npy',mmap_mode='r')
U=np.load(D+'valid_unit.npy'); R=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
s=np.flatnonzero(R==1)[3]; m=np.asarray(VM[s]).astype(int); x=np.asarray(VX[s],np.float32); y=np.asarray(VY[s])
dx=np.r_[np.zeros((1,112)),np.diff(x,axis=0)]
for t in range(1000,1150):
    f=''.join(['P' if (dx[t,0:22]!=0).any() else '.', 'V' if (dx[t,22:44]!=0).any() else '.', 'T' if (dx[t,44:52]!=0).any() else '.', 'p' if (dx[t,52:74]!=0).any() else '.', 'v' if (dx[t,74:96]!=0).any() else '.','E' if x[t,110]<-5 else '.'])
    print(t,m[t],f,'a0 %.2f a7 %.2f a5 %.2f a6 %.2f'%(x[t,104],x[t,111],x[t,109],x[t,110]),'y %.2f %.2f'%tuple(y[t]))
