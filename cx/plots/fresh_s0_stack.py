"""Is the exactly-observable spread s0 (= -(t0+t1) on touch rows, = -loser-2 on run rows; a deterministic function of the current i0 book)
fully used by the model? Stack [p, s0, p*s0] per regime, fit V1 scored, score V2. LE8T x4."""
import numpy as np, sys
sys.path.insert(0,'/workspace/cx'); from common import splits
D='/workspace/cx/data/'
VY=np.load(D+'valid_y.npy',mmap_mode='r'); VM=np.load(D+'valid_m.npy',mmap_mode='r'); U=np.load(D+'valid_unit.npy')
reg=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
sp=splits(); v1,v2=sp['v1'],sp['v2']
P=np.clip(sum(np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'][:,99:].astype(np.float32) for s in (300,400,500,600))/4,-2,2)
Yr=np.asarray(VY)[:,99:]; m=np.asarray(VM)[:,99:]
yi=np.round(Yr/U[:,None,None]).astype(int)
s0=np.where(np.maximum(yi[...,0],yi[...,1])<=0, -(yi[...,0]+yi[...,1]), -np.minimum(yi[...,0],yi[...,1])-2).astype(np.float32)
y=np.clip(Yr,-2,2).astype(np.float32)
def wp(yy,pp):
    w=np.abs(yy).astype(np.float64); s=w.sum(); my=(w*yy).sum()/s; mp=(w*pp).sum()/s
    return (w*(yy-my)*(pp-mp)).sum()/np.sqrt((w*(yy-my)**2).sum()*(w*(pp-mp)**2).sum())
def get(ids):
    mm=m[ids]; r=np.broadcast_to(reg[ids][:,None],mm.shape)[mm]; uu=np.broadcast_to(U[ids][:,None],mm.shape)[mm]
    return y[ids][mm], P[ids][mm], r, s0[ids][mm]*uu
ya,pa,ra,sa=get(v1); yb,pb,rb,sb=get(v2)
for g in range(4): print('regime',g,'s0 (ticks) dist V2 scored', np.unique(np.round(sb[rb==g]/U[reg==g][0]).astype(int),return_counts=True)[1][:6])
for t in range(2):
    new=pb[:,t].copy()
    for g in range(4):
        ka=ra==g; kb=rb==g; w=np.abs(ya[ka,t])
        f=lambda p,s: np.c_[p,s,p*s,np.ones(len(p))]
        A=f(pa[ka,t],sa[ka]); coef=np.linalg.lstsq(A*np.sqrt(w)[:,None],ya[ka,t]*np.sqrt(w),rcond=None)[0]
        new[kb]=f(pb[kb,t],sb[kb])@coef
        print(f' t{t} r{g} corr(y,-s0) {np.corrcoef(yb[kb,t],-sb[kb])[0,1]:+.3f} coef {np.round(coef,3)} V2 raw {wp(yb[kb,t],pb[kb,t]):.4f} +s0 {wp(yb[kb,t],new[kb]):.4f}')
    print(f't{t} V2 global raw {wp(yb[:,t],pb[:,t]):.4f} +s0 {wp(yb[:,t],new):.4f}')
