"""Cross-sequence identity check: do i0 (or i1) book states of one valid sequence appear in another valid sequence?"""
import numpy as np, collections, sys
D='/workspace/cx/data/'
X=np.load(D+'valid_x.npy',mmap_mode='r'); N=X.shape[0]
H0={}; H1={}
def hashes(b):
    v=np.ascontiguousarray(b).view(np.uint8).reshape(b.shape[0],-1)
    # 64-bit hash via random projection of bytes
    return (v.astype(np.uint64)*R[:v.shape[1]]).sum(1)
rng=np.random.RandomState(0); R=rng.randint(1,2**62,size=104*2,dtype=np.int64).astype(np.uint64)
own0=[];own1=[]
for s in range(N):
    x=np.asarray(X[s])
    a=x[:,0:52]; b=x[:,52:104]
    ca=np.flatnonzero(np.any(a[1:]!=a[:-1],1))+1; cb=np.flatnonzero(np.any(b[1:]!=b[:-1],1))+1
    ha=np.unique(hashes(a[ca])); hb=np.unique(hashes(b[cb]))
    own0.append(ha); own1.append(hb)
    if s%200==0: print(s,len(ha),len(hb),flush=True)
np.savez('/tmp/claude-0/-workspace/80f324e4-964b-4f96-9c62-5dab9afffa50/scratchpad/vhash.npz',*own0,*own1)
allh=np.concatenate([np.c_[h,np.full(len(h),s),np.zeros(len(h),np.uint64)] for s,h in enumerate(own0)]+[np.c_[h,np.full(len(h),s),np.ones(len(h),np.uint64)] for s,h in enumerate(own1)])
o=np.argsort(allh[:,0],kind='stable'); allh=allh[o]
same=allh[1:,0]==allh[:-1,0]
idx=np.flatnonzero(same)
pairs=collections.Counter()
for i in idx:
    a=allh[i];b=allh[i+1]
    if a[1]!=b[1] or a[2]!=b[2]: pairs[(int(a[1]),int(a[2]),int(b[1]),int(b[2]))]+=1
print('n cross matches',sum(pairs.values()),'distinct pairs',len(pairs))
for k,v in pairs.most_common(40): print(k,v)
