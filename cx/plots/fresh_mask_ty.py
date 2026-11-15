"""Target-aware mask model: does P(scored | x, label) differ from P(scored | x)? LightGBM on valid, sequence split.
Features: current row (112), rows since i0 event, LE8T predictions; + label class one-hot (and s0) for the target-aware variant."""
import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss
D='/workspace/cx/data/'
X=np.load(D+'valid_x.npy',mmap_mode='r'); VY=np.load(D+'valid_y.npy',mmap_mode='r'); VM=np.load(D+'valid_m.npy',mmap_mode='r'); U=np.load(D+'valid_unit.npy')
reg=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
Pz=[np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'] for s in (300,400,500,600)]
for g in (3,0):
    ids=np.flatnonzero(reg==g)[:300]
    F=[];T=[];C=[];G=[]
    for j,s in enumerate(ids):
        x=np.asarray(X[s,99:],np.float32); y=np.round(np.asarray(VY[s,99:])/U[s]).astype(int); m=np.asarray(VM[s,99:])
        p=sum(z[s,99:].astype(np.float32) for z in Pz)/4
        ev=x[:,110]<-5; last=np.maximum.accumulate(np.where(ev,np.arange(len(ev)),-10**6)); since=np.minimum(np.arange(len(ev))-last,5000)
        sel=np.arange(0,len(m),3)
        t0=y[sel,0];t1=y[sel,1]
        cls=np.select([t0<=-3,(t0<0)&(t1==0),(t0==0)&(t1<0),t0>0,(t0<0)&(t1<0)],[0,1,2,3,4],5)
        F.append(np.c_[x[sel],since[sel],p[sel]]); T.append(m[sel]); C.append(np.c_[np.eye(6)[cls],-(t0+t1),np.maximum(t0,t1)]); G.append(np.full(len(sel),j))
    F=np.concatenate(F);T=np.concatenate(T);C=np.concatenate(C);G=np.concatenate(G)
    tr=G%3!=0; te=~tr
    kw=dict(n_estimators=400,num_leaves=63,learning_rate=.05,min_child_samples=200,verbose=-1,subsample=.5,subsample_freq=1)
    m0=lgb.LGBMClassifier(**kw).fit(F[tr],T[tr]); p0=m0.predict_proba(F[te])[:,1]
    FC=np.c_[F,C]; m1=lgb.LGBMClassifier(**kw).fit(FC[tr],T[tr]); p1=m1.predict_proba(FC[te])[:,1]
    print(f'regime {g}: n_test {te.sum()} base {T[te].mean():.4f} | x-only AUC {roc_auc_score(T[te],p0):.4f} LL {log_loss(T[te],p0):.5f} | x+label AUC {roc_auc_score(T[te],p1):.4f} LL {log_loss(T[te],p1):.5f}')
    cls=C[te,:6].argmax(1); names=['run-dn(<=-3)','touch-dn','touch-up','run-up(>0)','both<0','other']
    for c in range(6):
        k=cls==c
        if k.sum()>1000: print(f'   {names[c]:13s} share {k.mean():.3f}  mean P(sc|x) {p0[k].mean():.4f}  mean P(sc|x,y) {p1[k].mean():.4f}  actual {T[te][k].mean():.4f}  ratio-std {np.std(p1[k]/np.maximum(p0[k],1e-4)):.3f}')
