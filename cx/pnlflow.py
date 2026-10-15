"""Maximum-likelihood post-nonlinear ICA on transitions: s = W g(z), increments of s Laplace-sparse.
NLL = sum_j |ds_j| - log|det W| - sum_k log g_k'(z_t,k)   (the Jacobian term prevents collapse)."""
import numpy as np, torch, sys
from common import *
torch.manual_seed(0); dev='cuda'
X,Y=load('train'); sp=splits()
lo,hi=map(int,sys.argv[1].split(':')); pc=tuple(map(int,sys.argv[2].split(':'))); C=hi-lo; shared=len(sys.argv)>3
x=np.asarray(X[sp['fit'][:400]]).astype(np.float32)
z1=x[:,1:,lo:hi].reshape(-1,C); z0=x[:,:-1,lo:hi].reshape(-1,C)
pch=(x[:,1:,pc[0]:pc[1]]!=x[:,:-1,pc[0]:pc[1]]).any(-1).reshape(-1)
k=(z1!=z0).any(1)&~pch; z1=torch.tensor(z1[k]).to(dev); z0=torch.tensor(z0[k]).to(dev); n=len(z1); print('transitions',n,flush=True)
nt=200000; zt1,zt0=z1[:nt],z0[:nt]; z1,z0=z1[nt:],z0[nt:]
K=80; a,b=-2.7,2.7
theta=torch.zeros(1 if shared else C,K,device=dev,requires_grad=True)
Wm=torch.eye(C,device=dev).requires_grad_(True)
def g(z):
    th=theta.expand(C,K); sl=torch.nn.functional.softplus(th)+0.02        # slopes per bin (>0)
    cum=torch.cat([torch.zeros(C,1,device=dev),torch.cumsum(sl,1)],1)*(b-a)/K
    u=((z-a)/(b-a)*K).clamp(0,K-1e-4); i=u.floor().long(); fr=u-i; ar=torch.arange(C,device=dev)[None].expand_as(i)
    return cum[ar,i]+fr*sl[ar,i]*(b-a)/K, sl[ar,i]
def nll(za,zb):
    ga,sa=g(za); gb,_=g(zb); ds=(ga-gb)@Wm.T
    return ds.abs().sum(1).mean()-torch.linalg.slogdet(Wm)[1]-torch.log(sa).sum(1).mean(), ds
opt=torch.optim.Adam([theta,Wm],3e-3)
def rep(tag):
    with torch.no_grad():
        l,ds=nll(zt1,zt0); e=ds**2; dom=e.max(1).values/e.sum(1)
        print(tag,'nll %.4f'%l.item(),'| median dominance %.3f  frac>0.9 %.3f  frac>0.99 %.3f'%(dom.median().item(),(dom>0.9).float().mean().item(),(dom>0.99).float().mean().item()),flush=True)
rep('init')
for it in range(1,8001):
    j=torch.randint(0,len(z1),(16384,),device=dev); l,_=nll(z1[j],z0[j]); opt.zero_grad(); l.backward(); opt.step()
    if it%2000==0: rep(str(it))
with torch.no_grad():
    _,ds=nll(zt1,zt0); a_=ds.abs().argmax(1); e=ds**2; dom=e.max(1).values/e.sum(1)
    print('which component dominates (share of rows):',(torch.bincount(a_,minlength=C).float()/len(a_)).cpu().numpy().round(3))
torch.save(dict(theta=theta.detach().cpu(),W=Wm.detach().cpu(),cols=(lo,hi),K=K,a=a,b=b),f'runs/pnl_{lo}_{hi}.pt')
