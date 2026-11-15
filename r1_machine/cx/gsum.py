"""Test: is there a shared monotone g with sum_k g(z_k) = const within a feature group? (normalisation hypothesis)"""
import numpy as np, torch
from common import *
X,Y=load('train'); sp=splits()
x=torch.tensor(np.asarray(X[sp['fit'][:400]][:, ::17]).astype(np.float32).reshape(-1,112)).cuda()
xt=torch.tensor(np.asarray(X[sp['hold'][:100]][:, ::17]).astype(np.float32).reshape(-1,112)).cuda()
K=400; lo,hi=-5.3,5.3
def g_of(theta,z):
    inc=torch.nn.functional.softplus(theta); cum=torch.cat([torch.zeros(1,device=z.device),torch.cumsum(inc,0)]); cum=cum/cum[-1]
    u=((z-lo)/(hi-lo)*K).clamp(0,K-1e-4); i=u.floor().long(); a=u-i
    return cum[i]*(1-a)+cum[i+1]*a
def test(cols,name,weights=False):
    z=x[:,cols]; zt=xt[:,cols]
    theta=torch.zeros(K,device='cuda',requires_grad=True); w=torch.zeros(len(cols),device='cuda',requires_grad=True)
    opt=torch.optim.Adam([theta,w],0.02)
    for it in range(3000):
        j=torch.randint(0,len(z),(65536,),device='cuda'); g=g_of(theta,z[j])
        if weights: g=g*torch.exp(w-w.mean())
        s=g.sum(1); loss=s.var()/g.var(0).sum()      # ratio: var of sum / sum of per-col variances (=1 if independent, 0 if exact constraint)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        g=g_of(theta,zt); 
        if weights: g=g*torch.exp(w-w.mean())
        r=(g.sum(1).var()/g.var(0).sum()).item()
        # baseline: identity g
        b=(zt.sum(1).var()/zt.var(0).sum()).item()
    print(f'{name:14s} var-ratio learned g: {r:.5f}   identity: {b:.4f}',flush=True)
    return theta.detach()
test(list(range(22,33)),'i0 bid v'); test(list(range(33,44)),'i0 ask v'); test(list(range(22,44)),'i0 all v')
test(list(range(0,11)),'i0 bid p'); test(list(range(11,22)),'i0 ask p'); test(list(range(0,22)),'i0 all p')
test(list(range(44,48)),'i0 dp'); test(list(range(48,52)),'i0 dv')
test(list(range(22,33)),'i0 bid v wts',True); test(list(range(0,22)),'i0 all p wts',True)
