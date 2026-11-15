"""Recover the linear mixing of the volume blocks: line-cluster small bulk increments (single-level updates), invert."""
import numpy as np, torch
from common import *
X,Y=load('train'); sp=splits(); dev='cuda'
x=np.asarray(X[sp['fit'][:500]]).astype(np.float32)
np.set_printoptions(linewidth=220,precision=2,suppress=True)
def lines(U,K,seed):
    g=torch.Generator(device=dev).manual_seed(seed); C=U[torch.randperm(len(U),device=dev,generator=g)[:K]].clone()
    for it in range(60):
        cs=(U@C.T); a=cs.abs().argmax(1); sg=torch.sign(cs.gather(1,a[:,None]))
        for j in range(K):
            mk=a==j
            if mk.any(): v=(U[mk]*sg[mk]).mean(0); C[j]=v/v.norm()
    cs=(U@C.T).abs().max(1).values; return C,cs.mean().item()
out={}
for name,(lo,hi),pc in [('i0b',(22,33),(0,22)),('i0a',(33,44),(0,22)),('i1b',(74,85),(52,74)),('i1a',(85,96),(52,74))]:
    z1=x[:,1:,lo:hi].reshape(-1,11); z0=x[:,:-1,lo:hi].reshape(-1,11)
    pch=(x[:,1:,pc[0]:pc[1]]!=x[:,:-1,pc[0]:pc[1]]).any(-1).reshape(-1)
    d=z1-z0; n=np.linalg.norm(d,axis=1); k=(n>0.05)&(n<0.6)&~pch&(np.abs(z0).max(1)<1.6)&(np.abs(z1).max(1)<1.6)
    U=torch.tensor((d[k]/n[k,None])[:600000]).to(dev)
    best=max((lines(U,11,s) for s in range(6)),key=lambda r:r[1]); C=best[0]
    cs=(U@C.T).abs(); a=cs.argmax(1); cnt=torch.bincount(a,minlength=11).cpu().numpy()
    G=(C@C.T).cpu().numpy(); cond=np.linalg.cond(C.cpu().numpy())
    W=np.linalg.inv(C.cpu().numpy().T)            # z = C^T s  ->  s = W z
    ds=d[k][:600000]@W.T; e=ds**2; dom=e.max(1)/e.sum(1)
    # all increments (no price change), not only small/bulk
    kk=(n>0)&~pch; dsa=d[kk][:1000000]@W.T; ea=dsa**2; doma=ea.max(1)/ea.sum(1)
    print(name,'fit %.3f'%best[1],'cluster sizes',cnt,'cond %.1f'%cond,'max offdiag |G| %.2f'%np.abs(G-np.eye(11)).max())
    print('    unmixed increments: 1-sparse (dom>0.9) on fit rows %.3f | on ALL no-price-change increments %.3f (dom>0.99: %.3f)'%((dom>0.9).mean(),(doma>0.9).mean(),(doma>0.99).mean()))
    out[name]=dict(C=C.cpu().numpy(),W=W,cols=(lo,hi))
import pickle; pickle.dump(out,open('runs/unmix.pkl','wb'))
