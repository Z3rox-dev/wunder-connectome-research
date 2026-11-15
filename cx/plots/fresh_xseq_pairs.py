import numpy as np
D='/workspace/cx/data/'
X=np.load(D+'valid_x.npy',mmap_mode='r'); C=np.load(D+'valid_chain_pos.npy'); U=np.load(D+'valid_unit.npy')
rng=np.random.RandomState(0); R=rng.randint(1,2**62,size=104*2,dtype=np.int64).astype(np.uint64)
def hashes(b):
    v=np.ascontiguousarray(b).view(np.uint8).reshape(b.shape[0],-1); return (v.astype(np.uint64)*R[:v.shape[1]]).sum(1)
pairs=[(58,1775),(1732,1769),(849,1479),(611,1495),(1029,1475),(755,1693),(53,743),(18,968),(678,713)]
for a,b in pairs:
    xa=np.asarray(X[a]); xb=np.asarray(X[b])
    ha=hashes(xa[:,:52]); hb=hashes(xb[:,:52])
    common=np.intersect1d(ha,hb)
    ra=np.flatnonzero(np.isin(ha,common)); rb=np.flatnonzero(np.isin(hb,common))
    print(a,b,'chain',C[:,a],C[:,b],'unit',U[a],U[b],'ncommon',len(common),'rows a',ra.min(),ra.max(),len(ra),'rows b',rb.min(),rb.max(),len(rb))
