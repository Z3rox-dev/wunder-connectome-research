"""Is -(t0+t1) on large-tick 'touch' rows a function of the CURRENT i0 book (= current spread)?"""
import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
D='/workspace/cx/data/'
X=np.load(D+'valid_x.npy',mmap_mode='r'); Y=np.load(D+'valid_y.npy',mmap_mode='r'); U=np.load(D+'valid_unit.npy')
ids=np.flatnonzero(np.abs(U-.657)<.01)[:120]
xs=[];ss=[];gs=[];ks=[]
for g,s in enumerate(ids):
    x=np.asarray(X[s,99:],np.float32); y=np.round(np.asarray(Y[s,99:])/U[s]).astype(int)
    sm=y.sum(1); t=(np.maximum(y[:,0],y[:,1])<=0)   # touch rows (no positive side)
    k=t&((sm==-1)|(sm==-2))
    sel=np.flatnonzero(k)[::5]
    xs.append(x[sel,:52]); ss.append(-sm[sel]-1); gs.append(np.full(len(sel),g))
    # also: is sum constant for run rows? record run rows sum and kind
x=np.concatenate(xs); s=np.concatenate(ss); g=np.concatenate(gs)
tr=g<80; te=~tr
m=lgb.LGBMClassifier(n_estimators=300,num_leaves=63,learning_rate=.1,verbose=-1).fit(x[tr],s[tr])
p=m.predict_proba(x[te])[:,1]
print('rows',len(s),'P(s=2)',s.mean(),'AUC current-book -> spread-proxy',roc_auc_score(s[te],p),'acc',((p>.5)==s[te]).mean())
from collections import Counter
# apply to all rows of held-out seqs: tabulate (t0,t1, predicted spread)
for u_ in [.657,.469,.241,.125]:
    ids2=np.flatnonzero(np.abs(U-u_)<.01)[80:120] if u_==.657 else np.flatnonzero(np.abs(U-u_)<.01)[:120]
    if u_!=.657:
        xs=[];ss=[];gs=[]
        for g_,s_ in enumerate(ids2):
            x_=np.asarray(X[s_,99:],np.float32); y_=np.round(np.asarray(Y[s_,99:])/U[s_]).astype(int)
            t_=np.maximum(y_[:,0],y_[:,1])<=0; sel=np.flatnonzero(t_)[::5]
            xs.append(x_[sel,:52]); ss.append(-y_[sel].sum(1)); gs.append(np.full(len(sel),g_))
        xx=np.concatenate(xs); sss=np.concatenate(ss); gg=np.concatenate(gs)
        print(u_, 'touch-row sum dist', sorted(Counter(sss).items())[:12])
        mm=lgb.LGBMClassifier(n_estimators=300,num_leaves=63,learning_rate=.1,verbose=-1).fit(xx[gg<80],np.minimum(sss[gg<80],6))
        pr=mm.predict(xx[gg>=80]); print('   held-out acc of current-book -> -(t0+t1) on touch rows', (pr==np.minimum(sss[gg>=80],6)).mean())
        model=mm; ids2=ids2[80:]
    else:
        model=m
    c=Counter()
    for s_ in ids2:
        x_=np.asarray(X[s_,99:],np.float32); y_=np.round(np.asarray(Y[s_,99:])/U[s_]).astype(int)
        r=np.flatnonzero(np.maximum(y_[:,0],y_[:,1])>0)[::3]
        if len(r)==0: continue
        sp=model.predict(x_[r,:52]); sp = sp+1 if u_==.657 else sp
        for a,b,c_ in zip(y_[r,0],y_[r,1],sp): c[(a,b,int(c_))]+=1
    print(u_,'run rows (t0,t1,spread_hat):',c.most_common(24))
