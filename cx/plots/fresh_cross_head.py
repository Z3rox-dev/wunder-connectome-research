"""Use both heads for each target: p0' = a p0 + b p1 (+c) per regime, fit on V1 scored rows (|y|-weighted LS), score V2. LE8T x4 train-only."""
import numpy as np, sys
sys.path.insert(0,'/workspace/cx'); from common import splits
D='/workspace/cx/data/'
VY=np.load(D+'valid_y.npy',mmap_mode='r'); VM=np.load(D+'valid_m.npy',mmap_mode='r'); U=np.load(D+'valid_unit.npy')
reg=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
sp=splits(); v1,v2=sp['v1'],sp['v2']
P=np.clip(sum(np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'][:,99:].astype(np.float32) for s in (300,400,500,600))/4,-2,2)
y=np.clip(np.asarray(VY)[:,99:],-2,2).astype(np.float32); m=np.asarray(VM)[:,99:]
def wp(yy,pp):
    w=np.abs(yy).astype(np.float64); s=w.sum(); my=(w*yy).sum()/s; mp=(w*pp).sum()/s
    return (w*(yy-my)*(pp-mp)).sum()/np.sqrt((w*(yy-my)**2).sum()*(w*(pp-mp)**2).sum())
def get(ids):
    mm=m[ids]; r=np.broadcast_to(reg[ids][:,None],mm.shape)[mm]
    return y[ids][mm], P[ids][mm], r
ya,pa,ra=get(v1); yb,pb,rb=get(v2)
for g in range(4):
    k=ra==g; print('regime',g,'corr(p0,p1) on scored V1', round(np.corrcoef(pa[k,0],pa[k,1])[0,1],4), ' corr(y0,y1)', round(np.corrcoef(ya[k,0],ya[k,1])[0,1],4))
tot_old=[];tot_new=[]
for t in range(2):
    new=pb[:,t].copy()
    for g in range(4):
        ka=ra==g; kb=rb==g; w=np.abs(ya[ka,t])
        A=np.c_[pa[ka,0],pa[ka,1],np.ones(ka.sum())]; coef=np.linalg.lstsq(A*np.sqrt(w)[:,None], ya[ka,t]*np.sqrt(w),rcond=None)[0]
        new[kb]=np.c_[pb[kb,0],pb[kb,1],np.ones(kb.sum())]@coef
        print(f' t{t} r{g} coef {np.round(coef,3)}  V2 raw {wp(yb[kb,t],pb[kb,t]):.4f} new {wp(yb[kb,t],new[kb]):.4f}')
    print(f't{t} V2 global raw {wp(yb[:,t],pb[:,t]):.4f} new {wp(yb[:,t],new):.4f}')
