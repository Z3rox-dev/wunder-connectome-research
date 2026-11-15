"""Per-column monotone g_k (increasing or decreasing via signed weight): sum_k s_k g_k(z_k) = const ?"""
import numpy as np, torch, sys
from common import *
X,Y=load('train'); sp=splits()
x=torch.tensor(np.asarray(X[sp['fit'][:400]][:, ::17]).astype(np.float32).reshape(-1,112)).cuda()
xt=torch.tensor(np.asarray(X[sp['hold'][:100]][:, ::17]).astype(np.float32).reshape(-1,112)).cuda()
K=200; lo,hi=-5.3,5.3
def g_of(theta,z):
    inc=torch.nn.functional.softplus(theta); cum=torch.cat([torch.zeros(theta.shape[0],1,device=z.device),torch.cumsum(inc,1)],1); cum=cum/cum[:,-1:]
    u=((z-lo)/(hi-lo)*K).clamp(0,K-1e-4); i=u.floor().long(); a=u-i
    ar=torch.arange(z.shape[1],device=z.device)[None].expand_as(i)
    return cum[ar,i]*(1-a)+cum[ar,i+1]*a
def test(cols,name,iters=4000):
    z=x[:,cols]; zt=xt[:,cols]; C=len(cols)
    best=None
    theta=torch.zeros(C,K,device='cuda',requires_grad=True); w=torch.zeros(C,device='cuda',requires_grad=True)
    opt=torch.optim.Adam([theta,w],0.02)
    for it in range(iters):
        j=torch.randint(0,len(z),(65536,),device='cuda'); g=g_of(theta,z[j])*w.exp()
        s=g.sum(1); loss=s.var()/g.var(0).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        g=g_of(theta,zt)*w.exp(); r=(g.sum(1).var()/g.var(0).sum()).item()
    print(f'{name:14s} var-ratio per-col g: {r:.5f}  col weights {np.round((w-w.max()).exp().detach().cpu().numpy(),2)}',flush=True)
for a in sys.argv[1:]:
    lo_,hi_=map(int,a.split(':')); test(list(range(lo_,hi_)),a)
