"""Selection-effect emulation. Does learning on the true scored-row population (E[y|x,m=1]) beat learning on
causal-mask-weighted rows (E[y|x], what train members see via train_pm)? And does a FUTURE-aware mask weight recover it?
Corrector = LightGBM residual on init_score c*p with small causal features, fit on half A rows (all rows>=99, labels known),
weights |y| * w,  w in {1, pm_causal, pm_future, m_true}; evaluated on half B scored rows (global metric over this subset)."""
import numpy as np, sys, lightgbm as lgb
sys.path.insert(0,'/workspace/cx'); from common import splits
from harness import wc
d=np.load('maskfeat.npz'); Fc,Ff,M,S,R=d['Fc'],d['Ff'],d['M'].astype(np.float32),d['S'],d['R']
PP=np.load('/tmp/claude-0/-workspace/2873ed23-ad53-4fc5-ba56-4bb5d0505cc6/scratchpad/fresh/ens8_valid.npy',mmap_mode='r')
VY=np.load('/workspace/cx/data/valid_y.npy',mmap_mode='r')
seqs=np.unique(S); P=np.concatenate([np.asarray(PP[s,99:],np.float32) for s in seqs]); Y=np.concatenate([np.asarray(VY[s,99:],np.float32) for s in seqs])
assert len(P)==len(S)
v1=np.isin(S,splits()['v1'])
mprm=dict(objective='binary',learning_rate=0.1,num_leaves=127,min_data_in_leaf=200,feature_fraction=0.8,bagging_fraction=0.5,bagging_freq=1,verbose=-1,num_threads=8)
def crossfit_mask(idx,X):
    """2-fold by sequence inside idx."""
    out=np.zeros(len(idx),np.float32); ss=S[idx]; fold=((ss.astype(np.int64)*2654435761)%7)%2
    for f in range(2):
        a=idx[fold!=f]; b=fold==f
        rng=np.random.default_rng(f); a=rng.choice(a,min(len(a),2500000),replace=False)
        bst=lgb.train(mprm,lgb.Dataset(X[a],M[a]),300); out[b]=bst.predict(X[idx[b]])
    return out
CF=list(range(Fc.shape[1]))
rprm=dict(objective='regression',learning_rate=0.05,num_leaves=31,min_data_in_leaf=2000,feature_fraction=0.8,bagging_fraction=0.7,bagging_freq=1,lambda_l2=10,verbose=-1,num_threads=8)
def gscore(Yb,Pb):
    return np.mean([wc(Yb[:,k],Pb[:,k]) for k in range(2)])
PB=np.load('/workspace/cx/data/valid_pm_fromv2.npy',mmap_mode='r'); PMB=np.concatenate([np.asarray(PB[s,99:],np.float32) for s in seqs])
for nm,(A,B) in {'V1->V2':(v1,~v1)}.items():
    ia=np.flatnonzero(A); ib=np.flatnonzero(B&(M>0))
    pmc=crossfit_mask(ia,Fc); pmf=crossfit_mask(ia,np.c_[Fc,Ff])
    print(nm,'mask pred mean c %.3f f %.3f true %.3f'%(pmc.mean(),pmf.mean(),M[ia].mean()),flush=True)
    res=['raw %.5f'%gscore(Y[ib],P[ib])]
    rr={}
    from sklearn.metrics import roc_auc_score
    print('AUC on A: causal %.4f future %.4f bi(prod) %.4f'%(roc_auc_score(M[ia],pmc),roc_auc_score(M[ia],pmf),roc_auc_score(M[ia],PMB[ia])),flush=True)
    for wn,w in [('pm_bi_prod',PMB[ia]),('m_true',M[ia]),('pm_future',pmf),('pm_causal',pmc)]:
        pr=np.zeros((len(ib),2))
        for r in range(4):
            a=ia[R[ia]==r]; wa=w[R[ia]==r]; br=R[ib]==r; b=ib[br]
            Xa=np.c_[P[a],Fc[a][:,:]]; Xb=np.c_[P[b],Fc[b]]
            for k in range(2):
                yk=np.clip(Y[a,k],-2,2); ww=np.abs(yk)*wa; c=(ww*yk*P[a,k]).sum()/(ww*P[a,k]**2).sum()
                bst=lgb.train(rprm,lgb.Dataset(Xa,yk,weight=ww,init_score=c*P[a,k]),200)
                pr[br,k]=c*P[b,k]+bst.predict(Xb)
        rr[wn]=pr; g=gscore(Y[ib],pr)
        per=[gscore(Y[ib][R[ib]==r],pr[R[ib]==r]) for r in range(4)]
        res.append('%s %.5f [%s]'%(wn,g,' '.join('%.4f'%v for v in per)))
        print(nm,res[-1],flush=True)
    print(nm,'raw per regime',[round(gscore(Y[ib][R[ib]==r],P[ib][R[ib]==r]),4) for r in range(4)],flush=True)
