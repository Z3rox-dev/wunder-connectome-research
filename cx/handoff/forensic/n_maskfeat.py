"""Mask forensics: per-row causal + future features on all rows (>=99) of a subset of valid seqs."""
import numpy as np, sys
from multiprocessing import Pool
D='/workspace/cx/data/'
U=np.load(D+'valid_unit.npy'); RG=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
def since(ev):
    t=np.arange(len(ev)); last=np.maximum.accumulate(np.where(ev,t,-10**6)); return np.minimum(t-last,10**5)
def until(ev):
    t=np.arange(len(ev)); idx=np.flatnonzero(ev); k=np.searchsorted(idx,t,side='left')
    return np.where(k<len(idx),idx[np.minimum(k,len(idx)-1)]-t,10**5)
def cnt(ev,k):
    c=np.cumsum(ev); return c-np.r_[np.zeros(k),c[:-k]]
def feats(s):
    VX=np.load(D+'valid_x.npy',mmap_mode='r'); VY=np.load(D+'valid_y.npy',mmap_mode='r'); VM=np.load(D+'valid_m.npy',mmap_mode='r')
    x=np.asarray(VX[s],np.float32); y=np.asarray(VY[s],np.float32); m=np.asarray(VM[s])
    dx=np.r_[np.zeros((1,112),np.float32),np.diff(x,axis=0)]
    P=(dx[:,0:22]!=0).any(1); V=(dx[:,22:44]!=0).any(1); T=(dx[:,44:52]!=0).any(1); p=(dx[:,52:74]!=0).any(1); v=(dx[:,74:96]!=0).any(1); E=x[:,110]<-5; TR=x[:,109]<-5
    yc=np.r_[True,(np.diff(y,axis=0)!=0).any(1)]
    C=[x[:,0:4],x[:,22:26],x[:,33:37],x[:,44:52],x[:,104:112],
       np.c_[P,V,T,p,v,E,TR].astype(np.float32),
       np.c_[np.r_[False,E[:-1]],np.r_[False,P[:-1]],np.r_[False,T[:-1]]].astype(np.float32),
       np.log1p(np.c_[since(E),since(TR),since(p),since(V),since(P)]).astype(np.float32),
       np.c_[cnt(E,10),cnt(E,100),cnt(TR,100),cnt(p,100)].astype(np.float32)]
    Fc=np.concatenate(C,1)
    Ff=np.c_[np.log1p(np.c_[until(np.r_[E[1:],False]),until(np.r_[TR[1:],False]),until(np.r_[p[1:],False]),until(np.r_[P[1:],False])]),
             np.abs(y),(y==0).astype(np.float32),np.log1p(until(np.r_[yc[1:],False]))[:,None]].astype(np.float32)
    sel=np.arange(20000)>=99
    return Fc[sel],Ff[sel],m[sel],np.full(sel.sum(),s,np.int32)
if __name__=='__main__':
    sys.path.insert(0,'/workspace/cx'); 
    import pickle
    sp=np.load('splits.npz') if False else None
    from importlib import import_module
    ids=np.r_[np.arange(0,1873,3)]
    with Pool(28) as pool: out=pool.map(feats,ids,chunksize=2)
    Fc=np.concatenate([o[0] for o in out]); Ff=np.concatenate([o[1] for o in out]); M=np.concatenate([o[2] for o in out]); S=np.concatenate([o[3] for o in out])
    np.savez('maskfeat.npz',Fc=Fc,Ff=Ff,M=M,S=S,R=RG[S]); print(Fc.shape,Ff.shape,M.mean())
