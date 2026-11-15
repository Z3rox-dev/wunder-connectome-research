import numpy as np, sys, lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss
sys.path.insert(0,'/workspace/cx'); from common import splits
d=np.load('maskfeat.npz'); Fc,Ff,M,S,R=d['Fc'],d['Ff'],d['M'].astype(np.float32),d['S'],d['R']
v1=np.isin(S,splits()['v1']); 
rng=np.random.default_rng(0)
prm=dict(objective='binary',learning_rate=0.1,num_leaves=63,min_data_in_leaf=200,feature_fraction=0.8,bagging_fraction=0.5,bagging_freq=1,verbose=-1,num_threads=16)
for r in range(4):
    a=np.flatnonzero(v1&(R==r)); b=np.flatnonzero((~v1)&(R==r))
    a=rng.choice(a,min(len(a),600000),replace=False); b=rng.choice(b,min(len(b),400000),replace=False)
    out=[]
    for nm,X in [('causal',Fc),('causal+future',np.c_[Fc,Ff])]:
        bst=lgb.train(prm,lgb.Dataset(X[a],M[a]),150)
        pb=bst.predict(X[b]); out.append('%s AUC %.4f LL %.4f'%(nm,roc_auc_score(M[b],pb),log_loss(M[b],pb)))
    print('regime',r,'density %.3f'%M[b].mean(),' | '.join(out),flush=True)
