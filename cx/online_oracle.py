"""Upper bound for per-sequence online adaptation: with TRUE labels revealed after `delay` rows, fit a ridge correction of the
residual on the GRU hidden state, online within each sequence, and see how much the score could improve."""
import numpy as np, torch, sys
from common import *
VX,VY=load('valid'); VM=np.load(D+'valid_m.npy',mmap_mode='r'); sp=splits(); dev='cuda'
ck=torch.load('runs/Q1.pt',weights_only=False); m=Net(ck['dscale'],**ck['cfg']).to(dev); m.load_state_dict(ck['sd']); m.eval()
idx=sp['v2'][::3][:240]; y=np.asarray(VY[idx]); M=np.asarray(VM[idx])
H=[];P=[]
with torch.no_grad():
    for i in range(0,len(idx),40):
        x=torch.from_numpy(np.asarray(VX[idx[i:i+40]])).to(dev).float(); st=None; hs=[]; ps=[]
        for t in range(0,L,5000):
            o,st=m(x[:,t:t+5000],st); hs.append(m.last_o.float().half()); ps.append(o[...,:2].float())
        H.append(torch.cat(hs,1)); P.append(torch.cat(ps,1))
H=torch.cat(H).float(); P=torch.cat(P); Y=torch.from_numpy(y).to(dev).clamp(-2,2)
print('base',round(score(y,P.cpu().numpy(),M)[0],4),flush=True)
B=len(idx); F=H.shape[-1]+3; S=100
def phi(a,b): return torch.cat([H[:,a:b],P[:,a:b],torch.ones(B,b-a,1,device=dev)],-1)
def run(delay,lam,decay,eta=1.0):
    A=torch.zeros(2,B,F,F,device=dev); bv=torch.zeros(2,B,F,device=dev); out=P.clone(); I=torch.eye(F,device=dev)
    for t in range(S,L,S):
        a,b=t-S-delay,t-delay          # rows whose labels just became available
        if b>WARM:
            a=max(a,0); f=phi(a,b); r=Y[:,a:b]-P[:,a:b]
            for k in range(2):
                w=Y[:,a:b,k].abs()[...,None]
                A[k]=decay*A[k]+torch.einsum('btf,btg->bfg',f*w,f); bv[k]=decay*bv[k]+((f*w)*r[...,k:k+1]).sum(1)
            f2=phi(t,min(t+S,L))
            for k in range(2):
                wk=torch.linalg.solve(A[k]+lam*I,bv[k]); out[:,t:t+S,k]=P[:,t:t+S,k]+eta*torch.einsum('btf,bf->bt',f2,wk)
    return round(score(y,out.cpu().numpy(),M)[0],4)
for delay in (0,300):
    for lam in (30,300,3000):
        for decay in (1.0,0.98):
            print('delay',delay,'lam',lam,'decay',decay,'->',run(delay,lam,decay),flush=True)
