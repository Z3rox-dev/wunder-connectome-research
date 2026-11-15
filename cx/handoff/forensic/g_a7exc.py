import numpy as np
D='/workspace/cx/data/'
A=np.load('valid_a.npy',mmap_mode='r')
U=np.load(D+'valid_unit.npy'); R=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
TH={0:-0.2085,1:-0.1753,2:0.3679,3:0.4971}
tot=0; ex=[]
for s in range(1873):
    a=np.asarray(A[s]).astype(np.float32); th=TH[R[s]]
    z=(a[:,7]<-5)&(a[:,0]<th-0.002)&(a[:,0]>-5)
    nz=(a[:,7]>-5)&(a[:,0]>th+0.002)
    if z.any() or nz.any(): ex.append((s,R[s],np.flatnonzero(z)[:5],z.sum(),nz.sum()))
print('seqs with exceptions',len(ex))
for e in ex[:30]: print(e)
