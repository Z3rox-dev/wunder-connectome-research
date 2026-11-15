"""Leak-free version: s0_hat = LightGBM(current i0 book cols 0:52 -> spread in ticks), trained on TOUCH rows of a few V1 sequences
(where -(t0+t1) = spread exactly), predicted on all scored rows. Then stack [p, s0, p*s0] per regime, V1 scored -> V2 scored."""
import numpy as np, sys, lightgbm as lgb
sys.path.insert(0,'/workspace/cx'); from common import splits
D='/workspace/cx/data/'
X=np.load(D+'valid_x.npy',mmap_mode='r'); VY=np.load(D+'valid_y.npy',mmap_mode='r'); VM=np.load(D+'valid_m.npy',mmap_mode='r'); U=np.load(D+'valid_unit.npy')
reg=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
sp=splits(); v1,v2=sp['v1'],sp['v2']
P=np.clip(sum(np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'][:,99:].astype(np.float32) for s in (300,400,500,600))/4,-2,2)
m=np.asarray(VM)[:,99:]
S0=np.zeros(m.shape,np.float32)
for g in range(4):
    tr_ids=[s for s in v1 if reg[s]==g][:60]
    xs=[];ss=[]
    for s in tr_ids:
        x=np.asarray(X[s,99:,:52],np.float32); yi=np.round(np.asarray(VY[s,99:])/U[s]).astype(int)
        k=np.flatnonzero(np.maximum(yi[:,0],yi[:,1])<=0)[::4]; xs.append(x[k]); ss.append(-(yi[k,0]+yi[k,1]))
    clf=lgb.LGBMRegressor(n_estimators=300,num_leaves=127,learning_rate=.1,verbose=-1).fit(np.concatenate(xs),np.concatenate(ss))
    for s in np.flatnonzero(reg==g):
        mm=m[s]
        if mm.any(): S0[s,mm]=np.round(clf.predict(np.asarray(X[s,99:,:52],np.float32)[mm]))
    print('fitted spread model regime',g,flush=True)
np.save('/tmp/claude-0/-workspace/80f324e4-964b-4f96-9c62-5dab9afffa50/scratchpad/s0hat_scored.npy',S0)
y=np.clip(np.asarray(VY)[:,99:],-2,2).astype(np.float32)
# sanity: agreement with label-derived spread on touch rows
yi=np.round(np.asarray(VY)[:,99:]/U[:,None,None]).astype(int); touch=(np.maximum(yi[...,0],yi[...,1])<=0)&m
print('s0_hat agreement on scored touch rows', (S0[touch]==-(yi[...,0]+yi[...,1])[touch]).mean())
def wp(yy,pp):
    w=np.abs(yy).astype(np.float64); s=w.sum(); my=(w*yy).sum()/s; mp=(w*pp).sum()/s
    return (w*(yy-my)*(pp-mp)).sum()/np.sqrt((w*(yy-my)**2).sum()*(w*(pp-mp)**2).sum())
def get(ids):
    mm=m[ids]; r=np.broadcast_to(reg[ids][:,None],mm.shape)[mm]; uu=np.broadcast_to(U[ids][:,None],mm.shape)[mm]
    return y[ids][mm], P[ids][mm], r, S0[ids][mm]*uu
ya,pa,ra,sa=get(v1); yb,pb,rb,sb=get(v2)
f=lambda p,s: np.c_[p,s,p*s,np.ones(len(p))]
for t in range(2):
    new=pb[:,t].copy()
    for g in range(4):
        ka=ra==g; kb=rb==g; w=np.abs(ya[ka,t])
        A=f(pa[ka,t],sa[ka]); coef=np.linalg.lstsq(A*np.sqrt(w)[:,None],ya[ka,t]*np.sqrt(w),rcond=None)[0]
        new[kb]=f(pb[kb,t],sb[kb])@coef
        print(f' t{t} r{g} coef {np.round(coef,3)} V2 raw {wp(yb[kb,t],pb[kb,t]):.4f} +s0 {wp(yb[kb,t],new[kb]):.4f}',flush=True)
    print(f't{t} V2 global raw {wp(yb[:,t],pb[:,t]):.4f} +s0 {wp(yb[:,t],new):.4f}')
