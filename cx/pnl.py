"""Post-nonlinear ICA on increments: find per-column monotone g_k and unmixing so that increments are 1-sparse.
If it works, the 'book representation' is (orthogonal mix -> per-column monotone map) and we recover level volumes."""
import numpy as np, torch, sys
from common import *
torch.manual_seed(0)
X,Y=load('train'); sp=splits()
lo_c,hi_c=map(int,sys.argv[1].split(':')); C=hi_c-lo_c; shared=len(sys.argv)>2 and sys.argv[2]=='shared'
xx=np.asarray(X[sp['fit'][:300]]).astype(np.float32)
z1=xx[:,1:,lo_c:hi_c].reshape(-1,C); z0=xx[:,:-1,lo_c:hi_c].reshape(-1,C)
pc=(xx[:,1:,0:22]!=xx[:,:-1,0:22]).any(-1).reshape(-1) if lo_c<52 else (xx[:,1:,52:74]!=xx[:,:-1,52:74]).any(-1).reshape(-1)
k=(z1!=z0).any(1)&~pc
z1=torch.tensor(z1[k]).cuda(); z0=torch.tensor(z0[k]).cuda(); n=len(z1); print('rows',n,flush=True)
nt=n//10; zt1,zt0=z1[:nt],z0[:nt]; z1,z0=z1[nt:],z0[nt:]
K=120; lo,hi=-5.3,5.3
def g_of(theta,z):
    th=theta.expand(C,K) if shared else theta
    inc=torch.nn.functional.softplus(th); cum=torch.cat([torch.zeros(C,1,device=z.device),torch.cumsum(inc,1)],1)
    u=((z-lo)/(hi-lo)*K).clamp(0,K-1e-4); i=u.floor().long(); a=u-i
    ar=torch.arange(C,device=z.device)[None].expand_as(i)
    return cum[ar,i]*(1-a)+cum[ar,i+1]*a
theta=torch.zeros(1 if shared else C,K,device='cuda',requires_grad=True)
A=torch.zeros(C,C,device='cuda',requires_grad=True)   # skew param -> rotation
def unmix(theta,A,za,zb):
    d=g_of(theta,za)-g_of(theta,zb)
    d=d/(d.std(0,keepdim=True)+1e-8)
    cov=(d.T@d)/len(d); e,v=torch.linalg.eigh(cov); Wh=v@torch.diag(e.clamp_min(1e-6).rsqrt())@v.T
    R=torch.matrix_exp(A-A.T)
    return d@Wh@R.T
opt=torch.optim.Adam([theta,A],0.01)
def stats(s):
    e=s**2; dom=e.max(1).values/e.sum(1)
    return f'L1 {s.abs().mean().item():.4f}  median dom {dom.median().item():.3f}  frac dom>0.9 {(dom>0.9).float().mean().item():.3f}  >0.99 {(dom>0.99).float().mean().item():.3f}'
for it in range(6001):
    j=torch.randint(0,len(z1),(32768,),device='cuda'); s=unmix(theta,A,z1[j],z0[j])
    loss=s.abs().mean(); opt.zero_grad(); loss.backward(); opt.step()
    if it%1000==0:
        with torch.no_grad(): print(it,stats(unmix(theta,A,zt1[:200000],zt0[:200000])),flush=True)
torch.save(dict(theta=theta.detach().cpu(),A=A.detach().cpu()),f'/dev/shm/pnl_{lo_c}_{hi_c}.pt')
