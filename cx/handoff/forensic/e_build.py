"""Build causal slow/absolute features on scored rows of all valid sequences + ens8 baseline + y."""
import numpy as np, sys
from multiprocessing import Pool
D='/workspace/cx/data/'
P='/tmp/claude-0/-workspace/2873ed23-ad53-4fc5-ba56-4bb5d0505cc6/scratchpad/fresh/ens8_valid.npy'
U=np.load(D+'valid_unit.npy'); RG=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
def ema(v,hl):
    a=1-0.5**(1/hl); out=np.empty_like(v); s=v[0]
    # vectorised via lfilter
    from scipy.signal import lfilter
    y,_=lfilter([a],[1,-(1-a)],v,zi=[(1-a)*v[0]]); return y
def expmean(v):
    return np.cumsum(v)/np.arange(1,len(v)+1)
NAMES=[]
def feats(s):
    VX=np.load(D+'valid_x.npy',mmap_mode='r'); VY=np.load(D+'valid_y.npy',mmap_mode='r'); VM=np.load(D+'valid_m.npy',mmap_mode='r'); PP=np.load(P,mmap_mode='r')
    x=np.asarray(VX[s],np.float32); m=np.asarray(VM[s]).astype(bool); m[:99]=False
    a0=x[:,104]; ev=(x[:,110]<-5).astype(np.float64); tr=(x[:,109]<-5).astype(np.float64)
    dx=np.r_[np.zeros((1,112),np.float32),np.diff(x,axis=0)]
    i1p=(dx[:,52:74]!=0).any(1).astype(np.float64); i1v=(dx[:,74:96]!=0).any(1).astype(np.float64)
    dt=np.exp(3*a0.astype(np.float64)); dt[a0<-5]=0
    el=np.cumsum(dt); t=np.arange(20000,dtype=np.float64)
    F={}
    F['t']=t/20000
    F['logel']=np.log1p(el)
    F['el_per_row']=np.log1p(el/(t+1))
    F['a0_exp']=expmean(a0.astype(np.float64)); F['a0_e2k']=ema(a0.astype(np.float64),2000); F['a0_e8k']=ema(a0.astype(np.float64),8000)
    F['q_exp']=expmean(ev); F['q_e2k']=ema(ev,2000); F['q_e8k']=ema(ev,8000)
    F['tr_exp']=expmean(tr); F['tr_e2k']=ema(tr,2000)
    F['i1p_exp']=expmean(i1p); F['i1v_exp']=expmean(i1v)
    F['q_per_time']=np.log1p(np.cumsum(ev)/(el+1)*1000)
    F['a7_exp']=expmean(x[:,111].astype(np.float64))
    F['spr_exp']=expmean(x[:,0].astype(np.float64)); F['px1_exp']=expmean(x[:,1].astype(np.float64))
    F['vol_exp']=expmean(x[:,22:44].mean(1).astype(np.float64)); F['vol_e2k']=ema(x[:,22:44].mean(1).astype(np.float64),2000)
    F['i1vol_exp']=expmean(x[:,74:96].mean(1).astype(np.float64))
    for j,nm in zip([109,110,111,106,107],['r0a5','r0a6','r0a7','r0a2','r0a3']): F[nm]=np.full(20000,x[0,j],np.float64)
    # rows since last i0 quote change (exact count)
    last=np.maximum.accumulate(np.where(ev>0,np.arange(20000),-1)); F['rows_since']=np.log1p(t-last)
    # elapsed real time since last quote change (proxy sum dt)
    elc=el-np.where(last>=0,el[np.maximum(last,0)],0); F['time_since']=np.log1p(elc)
    names=list(F.keys())
    X=np.stack([F[k][m] for k in names],1).astype(np.float32)
    return names, X, np.asarray(VY[s],np.float32)[m], np.asarray(PP[s],np.float32)[m], np.full(m.sum(),s,np.int32), np.flatnonzero(m).astype(np.int32)
if __name__=='__main__':
    with Pool(28) as pool: out=pool.map(feats,range(1873),chunksize=4)
    names=out[0][0]
    X=np.concatenate([o[1] for o in out]); Y=np.concatenate([o[2] for o in out]); Pp=np.concatenate([o[3] for o in out]); S=np.concatenate([o[4] for o in out]); T=np.concatenate([o[5] for o in out])
    np.savez('feat1.npz',X=X,Y=Y,P=Pp,S=S,T=T,names=np.array(names),R=RG[S])
    print(X.shape, names)
