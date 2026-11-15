import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
D='/workspace/cx/data/'
X=np.load(D+'valid_x.npy',mmap_mode='r'); U=np.load(D+'valid_unit.npy')
for u in [.657,.125]:
    ids=np.flatnonzero(np.abs(U-u)<.01)[:100]
    F=[];T=[];G=[];S=[]
    for g,s in enumerate(ids):
        x=np.asarray(X[s],np.float32); e=(x[:,110]<-5)
        last=np.maximum.accumulate(np.where(e,np.arange(len(e)),0))
        since=np.arange(len(e))-last
        f=np.c_[x[1:-1], x[1:-1]-x[:-2]]; tt=e[2:]; ss=since[1:-1]
        k=ss>=5
        F.append(f[k]); T.append(tt[k]); G.append(np.full(k.sum(),g)); S.append(ss[k])
    F=np.concatenate(F);T=np.concatenate(T);G=np.concatenate(G);S=np.concatenate(S)
    tr=G<70
    m=lgb.LGBMClassifier(n_estimators=200,num_leaves=63,verbose=-1).fit(F[tr],T[tr])
    p=m.predict_proba(F[~tr])[:,1]; print(u,'QUIET rows (>=5 since event): next-row event AUC',round(roc_auc_score(T[~tr],p),4),'base',round(T.mean(),4), 'n',len(T))
    imp=m.booster_.feature_importance('gain'); o=np.argsort(-imp)[:12]; print('  top gain cols:',[(int(i),round(float(imp[i]/imp.sum()),3)) for i in o])
    for c in o[:5]:
        print('   col',int(c),'single AUC',round(roc_auc_score(T,F[:,c]),3))
