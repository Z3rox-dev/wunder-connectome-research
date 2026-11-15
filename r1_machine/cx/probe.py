import numpy as np, lightgbm as lgb, sys
from sklearn.metrics import roc_auc_score as auc
from common import *
VX,VY=load('valid'); VM=np.load(D+'valid_m.npy',mmap_mode='r'); sp=splits()
def feats(x):
    N,T,_=x.shape; d=np.zeros_like(x); d[:,1:]=x[:,1:]-x[:,:-1]; out=[x,d]
    for a in (0.3,0.05,0.01):
        e=np.zeros_like(x); acc=x[:,0].copy()
        for t in range(T): acc=acc+a*(x[:,t]-acc); e[:,t]=acc
        out.append(e)
    # event counters: rows since a6 reset, number of resets in last 50/500 rows
    ev=(x[...,110]<-5).astype(np.float32); cs=np.cumsum(ev,1)
    c50=cs-np.concatenate([np.zeros((N,50),np.float32),cs[:,:-50]],1); c500=cs-np.concatenate([np.zeros((N,500),np.float32),cs[:,:-500]],1)
    out.append(np.stack([c50,c500],-1))
    return np.concatenate(out,-1)
def build(key,n,Pfile):
    idx=sp[key]; y=np.asarray(VY[idx]); unit=np.array([np.abs(q[q!=0]).min() for q in y[...,0]]); k=np.flatnonzero(np.abs(unit-0.657)<0.01)[:n]
    x=np.asarray(VX[idx[k]]).astype(np.float32); y=y[k]; m=np.asarray(VM[idx[k]]).copy(); m[:,:99]=False; P=np.load(Pfile)[k]
    f=np.concatenate([feats(x),P],-1); t0=np.round(y[...,0]/0.6569).astype(int); t1=np.round(y[...,1]/0.6569).astype(int)
    return f[m],t0[m],t1[m],P[m],y[m]
fa,t0a,t1a,Pa,ya=build('v1',260,'/dev/shm/S1_v1.npy'); fb,t0b,t1b,Pb,yb=build('v2',200,'/dev/shm/S1_v2.npy')
print('rows',fa.shape,fb.shape,flush=True)
def cls(t): return np.where(t>0,2,np.where(t<=-3,0,np.where(t==0,3,1)))   # 0=D,1=N-,2=U,3=zero
ca,cb=cls(t0a),cls(t0b)
for nm,pos,neg in [('D vs N-',0,1),('U vs N-',2,1),('U vs D',2,0)]:
    sa=(ca==pos)|(ca==neg); sb=(cb==pos)|(cb==neg)
    for tag,cols in [('all feats+GRU',slice(None)),('GRU preds only',slice(-2,None))]:
        g=lgb.LGBMClassifier(n_estimators=500,num_leaves=63,learning_rate=0.03,subsample=0.5,subsample_freq=1,colsample_bytree=0.4,min_child_samples=200,verbose=-1,n_jobs=24).fit(fa[sa][:,cols],ca[sa]==pos)
        print(nm,tag,'AUC %.3f'%auc(cb[sb]==pos,g.predict_proba(fb[sb][:,cols])[:,1]),flush=True)
# direct regression of t0 (weighted) with GRU preds as features -> WP on v2 large-tick scored
for k in range(2):
    yy=np.clip(ya[:,k],-2,2); g=lgb.LGBMRegressor(n_estimators=600,num_leaves=63,learning_rate=0.03,subsample=0.5,subsample_freq=1,colsample_bytree=0.4,min_child_samples=200,verbose=-1,n_jobs=24).fit(fa,yy,sample_weight=np.abs(yy)+1e-6)
    print('t%d'%k,'WP GRU %.4f  stacked GBM %.4f'%(wcorr_np(yb[:,k],Pb[:,k]),wcorr_np(yb[:,k],g.predict(fb))),flush=True)
