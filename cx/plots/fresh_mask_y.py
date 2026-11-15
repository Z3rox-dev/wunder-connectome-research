"""Does the hidden mask depend on the label beyond what the model (features) sees? Large tick + others; LE8T 4-seed mean predictions (train-only)."""
import numpy as np
D='/workspace/cx/data/'
VY=np.load(D+'valid_y.npy',mmap_mode='r'); VM=np.load(D+'valid_m.npy',mmap_mode='r'); U=np.load(D+'valid_unit.npy'); X=np.load(D+'valid_x.npy',mmap_mode='r')
reg=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
for g in (3,0):
    ids=np.flatnonzero(reg==g)[:250]
    P=sum(np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'][ids,99:,0].astype(np.float32) for s in (300,400,500,600))/4
    y=np.round(np.asarray(VY[ids,99:,0])/U[ids][:,None]).astype(int); m=np.asarray(VM[ids,99:])
    a6=np.asarray(X[ids,99:,110],np.float32)
    ev=a6<-5; 
    # rows since last event
    since=np.zeros_like(y)
    for i in range(len(ids)):
        e=np.flatnonzero(ev[i]); last=np.zeros(y.shape[1],int)-10**6; last[e]=e; last=np.maximum.accumulate(last); since[i]=np.arange(y.shape[1])-last
    pb=np.digitize(P,np.quantile(P,[.1,.3,.5,.7,.9]))
    sb=np.digitize(since,[1,5,20,75,200])
    cls=np.select([y<=-3,y==-1,y==0,y>0],[0,1,2,3],4)
    print(f'regime {g}: rows {m.size}, scored frac {m.mean():.3f}')
    print('  P(scored | class) overall:', [round(float(m[cls==c].mean()),3) for c in range(4)], '(classes: <=-3, -1, 0, >0)' if g==3 else '')
    print('  within P-bin x since-bin cells, P(scored|class) ratio max/min class, and mean y scored vs unscored:')
    for b in range(6):
        for sbb in range(6):
            k=(pb==b)&(sb==sbb)
            if k.sum()<20000: continue
            ps=[m[k&(cls==c)].mean() if (k&(cls==c)).sum()>300 else np.nan for c in range(4)]
            print(f'   Pbin{b} since{sbb} n{k.sum():7d} scored {m[k].mean():.3f} P(sc|cls)', np.round(ps,3), f' E[y|sc] {y[k&m].mean():+.3f} E[y|unsc] {y[k&~m].mean():+.3f}')
