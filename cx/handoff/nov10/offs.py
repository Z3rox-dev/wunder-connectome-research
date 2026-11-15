import numpy as np, sys, os
sys.path.insert(0,'/workspace/cx'); os.chdir('/workspace/cx')
from common import *
Q='/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/q/'
VX,VY=load('valid'); VM=np.asarray(np.load(D+'valid_m.npy',mmap_mode='r')[:]).copy(); VM[:,:WARM]=False; yv=np.asarray(VY[:]).astype(np.float32)
U=np.load(D+'valid_unit.npy'); UN=np.array([.125,.241,.469,.657]); rv=np.argmin(np.abs(U[:,None]-UN[None]),1); sp=splits(); v2=np.zeros(1873,bool); v2[sp['v2']]=True
def get(n):
    for f in (Q+f'q_{n}.npz', f'/dev/shm/q_{n}.npz'):
        if os.path.exists(f): return np.load(f)['v'].astype(np.float32)
names=sys.argv[1].split(','); P=sum(get(n) for n in names)/len(names)
print('ens',names,'ALL %.4f'%score(yv,P,VM)[0])
print('regime | target | n scored | mean y (ticks) | mean pred | std y | wmean y (|y| w) | wmean pred')
for k in range(4):
    s=rv==k; m=VM[s]
    for j in range(2):
        y=yv[s][...,j][m]/UN[k]; p=P[s][...,j][m]/UN[k]; w=np.abs(y)
        ya=yv[s][...,j][:,WARM:]/UN[k]; pa=P[s][...,j][:,WARM:]/UN[k]
        print(f'r{k} t{j} n={m.sum():8d} mean y {y.mean():+.3f} pred {p.mean():+.3f} | std y {y.std():.2f} std p {p.std():.2f} | all rows: mean y {ya.mean():+.3f} pred {pa.mean():+.3f}')
# cross-fitted additive offset per (regime, target): fitted on one half of valid, applied to the other
def fit(sel):
    c=np.zeros((4,2),np.float32)
    for k in range(4):
        s=sel&(rv==k); m=VM[s]
        for j in range(2):
            y=yv[s][...,j][m]; p=P[s][...,j][m]; w=np.abs(y)
            # least-squares optimal constant for the |y|-weighted fit of y on p + c (slope fitted jointly)
            A=np.stack([p,np.ones_like(p)],1)*w[:,None]**.5; b=y*w**.5; sol=np.linalg.lstsq(A,b,rcond=None)[0]; c[k,j]=sol[1]/sol[0]
    return c
c1=fit(~v2); c2=fit(v2); print('offsets (ticks) fitted on V1:\n',(c1/UN[:,None]).round(3),'\non V2:\n',(c2/UN[:,None]).round(3))
P2=P.copy(); P2[v2]+=c1[rv[v2]][:,None,:]; P2[~v2]+=c2[rv[~v2]][:,None,:]
cells=[('ALL',np.ones(1873,bool)),('V2',v2),('V1',~v2)]+[(f'r{k}',rv==k) for k in range(4)]
print('cell      base    +offset   diff')
for n,s in cells: a=score(yv[s],P[s],VM[s])[0]; b=score(yv[s],P2[s],VM[s])[0]; print(f'{n:6s} {a:.4f}  {b:.4f}  {b-a:+.4f}')
# plain mean-residual offset (unweighted) variant
def fit2(sel):
    c=np.zeros((4,2),np.float32)
    for k in range(4):
        s=sel&(rv==k); m=VM[s]
        for j in range(2): c[k,j]=(yv[s][...,j][m]-P[s][...,j][m]).mean()
    return c
d1=fit2(~v2); d2=fit2(v2); P3=P.copy(); P3[v2]+=d1[rv[v2]][:,None,:]; P3[~v2]+=d2[rv[~v2]][:,None,:]
print('mean-residual offsets (ticks) V1:\n',(d1/UN[:,None]).round(3),'\nV2:\n',(d2/UN[:,None]).round(3))
for n,s in cells: a=score(yv[s],P[s],VM[s])[0]; b=score(yv[s],P3[s],VM[s])[0]; print(f'{n:6s} {a:.4f}  {b:.4f}  {b-a:+.4f}')
