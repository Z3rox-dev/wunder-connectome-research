import numpy as np
D='/workspace/cx/data/'
A=np.load('valid_a.npy',mmap_mode='r')
U=np.load(D+'valid_unit.npy'); R=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
for r in range(4):
    ids=np.flatnonzero(R==r)[:60]
    a=np.asarray(A[ids]).astype(np.float32)
    a0=a[:,:,0].ravel(); a7=a[:,:,7].ravel()
    z=a7<-5
    lo=a0[~z].max(); hi=a0[z&(a0>-5)].min()
    print('reg',r,'max a0 with a7>0: %.4f   min a0 with a7==0: %.4f'%(lo,hi))
    # per sequence
    out=[]
    for k in range(len(ids)):
        b0=a[k,:,0]; b7=a[k,:,7]; zz=b7<-5
        out.append((b0[~zz].max(), b0[zz&(b0>-5)].min() if (zz&(b0>-5)).any() else np.nan))
    out=np.array(out); print('   per-seq maxNZ', np.round(out[:12,0],3)); print('   per-seq minZ ', np.round(out[:12,1],3))
