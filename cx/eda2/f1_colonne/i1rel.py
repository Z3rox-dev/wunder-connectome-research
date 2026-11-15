import numpy as np
X=np.load('/workspace/cx/data/valid_x.npy',mmap_mode='r'); U=np.load('/workspace/cx/data/valid_unit.npy'); REG=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
rs=np.random.RandomState(5); ids=np.sort(rs.choice(len(X),240,replace=False))
rows=[]
for g in ids:
    x=np.asarray(X[g],dtype=np.float32)
    def nst(a,b): return len(np.unique(x[:,a:b],axis=0))
    e0=x[:,110]<-5; c1=np.r_[False,(np.abs(np.diff(x[:,52:74],axis=0))>0).any(1)]; c0=np.r_[False,(np.abs(np.diff(x[:,0:22],axis=0))>0).any(1)]
    v1=np.r_[False,(np.abs(np.diff(x[:,74:96],axis=0))>0).any(1)]
    t1=np.r_[False,(np.abs(np.diff(x[:,100:104],axis=0))>0).any(1)]
    lift=c1[e0].mean()/max(c1.mean(),1e-9)
    lift_next=c1[1:][e0[:-1]].mean()/max(c1.mean(),1e-9)
    lift_prev=c1[:-1][e0[1:]].mean()/max(c1.mean(),1e-9)
    rows.append((REG[g],nst(0,22),nst(52,74),e0.mean(),c0.mean(),c1.mean(),v1.mean(),lift,lift_prev,lift_next))
R=np.array(rows)
print('reg | i0 price states | i1 price states | i0 quote-chg rate | i0 price blk chg | i1 price blk chg | i1 vol chg | lift P(i1 px chg same row | i0 quote chg) | lift i1 chg 1 row BEFORE i0 | 1 row AFTER')
for r in range(4):
    m=R[:,0]==r; print(r, int(m.sum()), np.median(R[m,1:],0).round(3))
print('corr across seqs: i0 event rate vs i1 price chg rate', np.corrcoef(R[:,3],R[:,5])[0,1].round(3), ' vs i1 vol chg', np.corrcoef(R[:,3],R[:,6])[0,1].round(3))
for r in range(4):
    m=R[:,0]==r; print('  reg',r,'corr', np.corrcoef(R[m,3],R[m,5])[0,1].round(3), ' i1 states quantiles', np.quantile(R[m,2],[.1,.5,.9]))
