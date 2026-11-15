import numpy as np
from scipy.stats import norm
D='/workspace/cx/data/'
TX=np.load(D+'train_x.npy',mmap_mode='r'); VX=np.load(D+'valid_x.npy',mmap_mode='r')
Ut=np.load(D+'train_unit.npy'); Uv=np.load(D+'valid_unit.npy')
Rt=np.argmin(np.abs(Ut[:,None]-np.array([.125,.241,.469,.657])[None]),1); Rv=np.argmin(np.abs(Uv[:,None]-np.array([.125,.241,.469,.657])[None]),1)
rng=np.random.default_rng(0)
cols=[104,105,106,107,108,0,22,44,52,74]
qs=np.array([-2,-1,-.5,0,.5,1,2])
for r in range(4):
    it=rng.choice(np.flatnonzero(Rt==r),120,replace=False); iv=rng.choice(np.flatnonzero(Rv==r),60,replace=False)
    xt=np.concatenate([np.asarray(TX[i,::7][:,cols],np.float32) for i in it]); xv=np.concatenate([np.asarray(VX[i,::7][:,cols],np.float32) for i in iv])
    print('regime',r)
    for j,c in enumerate(cols):
        ft=(xt[:,j][:,None]<qs).mean(0); fv=(xv[:,j][:,None]<qs).mean(0)
        print('  col %3d train-Phi %s | valid-Phi %s | mean t %.3f v %.3f sd t %.3f v %.3f'%(c,np.round(ft-norm.cdf(qs),3),np.round(fv-norm.cdf(qs),3),xt[:,j].mean(),xv[:,j].mean(),xt[:,j].std(),xv[:,j].std()))
