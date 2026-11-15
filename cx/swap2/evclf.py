# classifier: is a block-change row an i0 event (a6 / a5 sentinel)? features = block at t and t-1 (+ change flags). Check it transfers (train->other seqs).
import numpy as np, lightgbm as lgb
from common import D
X=np.load(D+'train_x.npy',mmap_mode='r'); S=-5.19
def feats(x, b):     # b = slice of block cols for the instrument (prices 0:22 or trade 44:52)
    cur=x[:,b]; prv=np.r_[cur[:1],cur[:-1]]; prv2=np.r_[cur[:2],cur[:-2]]
    ch=np.r_[False,(np.diff(cur,axis=0)!=0).any(1)]; chp=np.r_[False,ch[:-1]]
    return np.c_[cur,prv,cur-prv,prv-prv2,chp], ch
def build(ids, off=0):
    F6=[];Y6=[];F5=[];Y5=[]
    for i in ids:
        x=np.asarray(X[i]).astype(np.float32)
        f,ch=feats(x,slice(off,off+22)); F6.append(f[ch]); Y6.append((x[:,110]<S)[ch])
        f,ch=feats(x,slice(off+44,off+52)); F5.append(f[ch]); Y5.append((x[:,109]<S)[ch])
    return np.concatenate(F6),np.concatenate(Y6),np.concatenate(F5),np.concatenate(Y5)
rng=np.random.RandomState(1); ids=rng.choice(len(X),400,replace=False)
a=build(ids[:300]); b=build(ids[300:])
for nm,(Ftr,Ytr,Fte,Yte) in dict(a6=(a[0],a[1],b[0],b[1]),a5=(a[2],a[3],b[2],b[3])).items():
    m=lgb.LGBMClassifier(n_estimators=300,num_leaves=63,learning_rate=.1,verbose=-1).fit(Ftr,Ytr)
    p=m.predict(Fte); print(nm,'test acc %.5f  base %.3f  prec %.4f rec %.4f'%((p==Yte).mean(),Yte.mean(),(Yte[p==1]).mean(),(p[Yte==1]).mean()))
    m.booster_.save_model(f'swap2/clf_{nm}.txt')
