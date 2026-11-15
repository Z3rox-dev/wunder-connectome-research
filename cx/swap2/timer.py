# rebuild a6/a5 of i0 from detected events (classifier on the block) + row timing a0 -> fit map, check R^2 on held-out seqs
import numpy as np, lightgbm as lgb
from common import D
X=np.load(D+'train_x.npy',mmap_mode='r'); S=-5.19
B6=lgb.Booster(model_file='swap2/clf_a6.txt'); B5=lgb.Booster(model_file='swap2/clf_a5.txt')
def feats(x,b):
    cur=x[:,b]; prv=np.r_[cur[:1],cur[:-1]]; prv2=np.r_[cur[:2],cur[:-2]]
    ch=np.r_[False,(np.diff(cur,axis=0)!=0).any(1)]; chp=np.r_[False,ch[:-1]]
    return np.c_[cur,prv,cur-prv,prv-prv2,chp], ch
def events(x,off):
    out=[]
    for b,B in ((slice(off,off+22),B6),(slice(off+44,off+52),B5)):
        f,ch=feats(x,b); e=np.zeros(len(x),bool); e[ch]=B.predict(f[ch])>.5; out.append(e)
    return out
def tfeat(a0,e):
    n=len(a0); F=np.zeros((n,4),np.float32); c=np.array([2.,3.,4.]); acc=np.zeros(3); k=0; seen=False
    E=np.exp(np.outer(a0.clip(-6,6),c))
    for t in range(n):
        if e[t]: acc[:]=0; k=0; seen=True
        else: acc+=E[t]; k+=1
        F[t,:3]=np.log(acc+1e-12) if k else -30; F[t,3]=k if seen else -1
    return F
def lastval(x,e):     # a2/a3 (intensity EMAs) at the last event row + a0 sum proxy: value of a7 at event
    idx=np.where(e,np.arange(len(e)),0); idx=np.maximum.accumulate(idx); return x[idx][:,[106,107,111]]
def build(ids,off=0,true=True):
    F6=[];F5=[];T6=[];T5=[];E6=[];E5=[]
    for i in ids:
        x=np.asarray(X[i]).astype(np.float32); e6,e5=events(x,off)
        A=x[:,[104,105,106,107,108,111]]; F6.append(np.c_[tfeat(x[:,104],e6),A,lastval(x,e6)]); F5.append(np.c_[tfeat(x[:,104],e5),A,lastval(x,e5)]); T6.append(x[:,110]); T5.append(x[:,109]); E6.append(e6); E5.append(e5)
    return [np.concatenate(v) for v in (F6,F5,T6,T5,E6,E5)]
rng=np.random.RandomState(2); ids=rng.choice(len(X),120,replace=False)
tr=build(ids[:80]); te=build(ids[80:])
for nm,fi,ti,ei in (('a6',0,2,4),('a5',1,3,5)):
    ok=(~tr[ei])&(tr[fi][:,3]>=0); m=lgb.LGBMRegressor(n_estimators=400,num_leaves=63,learning_rate=.05,verbose=-1).fit(tr[fi][ok],tr[ti][ok])
    p=np.where(te[ei],-5.199,m.predict(te[fi])); okt=te[fi][:,3]>=0; y=te[ti]
    print(nm,'event-row agreement (pred event & true sentinel) %.4f | R2 all rows %.4f | R2 non-event rows %.4f | corr %.4f'%(np.mean((te[ei])==(y<S)), 1-np.mean((p-y)[okt]**2)/np.var(y[okt]), 1-np.mean((p-y)[okt&~te[ei]]**2)/np.var(y[okt&~te[ei]]), np.corrcoef(p[okt],y[okt])[0,1]))
    m.booster_.save_model(f'swap2/map_{nm}.txt')
