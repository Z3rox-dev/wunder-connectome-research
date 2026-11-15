"""Leak probe: can the CURRENT row predict whether the NEXT row is an i0 event (a6) / the next event's direction? per-column importance."""
import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
D='/workspace/cx/data/'
X=np.load(D+'valid_x.npy',mmap_mode='r'); Y=np.load(D+'valid_y.npy',mmap_mode='r'); U=np.load(D+'valid_unit.npy')
ids=np.flatnonzero(np.abs(U-.657)<.01)[:100]
F=[];T=[];G=[]
for g,s in enumerate(ids):
    x=np.asarray(X[s],np.float32)
    e=(x[:,110]<-5)
    f=np.c_[x[1:-1], x[1:-1]-x[:-2]]
    F.append(f[::4]); T.append(e[2:][::4]); G.append(np.full(len(f[::4]),g))
F=np.concatenate(F);T=np.concatenate(T);G=np.concatenate(G)
tr=G<70
m=lgb.LGBMClassifier(n_estimators=200,num_leaves=63,verbose=-1).fit(F[tr],T[tr])
p=m.predict_proba(F[~tr])[:,1]; print('next-row event AUC',roc_auc_score(T[~tr],p),'base rate',T.mean())
imp=m.booster_.feature_importance('gain'); o=np.argsort(-imp)[:15]; print('top gain cols (>=112 = diff):',[(int(i),round(float(imp[i]/imp.sum()),3)) for i in o])
# per-a-column AUC
for c in range(104,112):
    try: print('col',c,'AUC',round(roc_auc_score(T,F[:,c]),3), 'diff AUC', round(roc_auc_score(T,F[:,112+c]),3))
    except Exception as ex: print(c,ex)
