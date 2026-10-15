"""Non-causal 'labeler': reconstruct the targets of an instrument from ITS OWN book/trade block only (52 cols, past + future).
Used to create pseudo-labels for the second instrument (role swap)."""
import numpy as np, torch, torch.nn as nn, sys, time
from common import *
torch.manual_seed(0); dev='cuda'; CH=2500
X,Y=load('train'); VX,VY=load('valid'); VM=np.load(D+'valid_m.npy',mmap_mode='r'); sp=splits(); fit=sp['fit']
s=np.asarray(X[fit[:64]]).astype(np.float32); dscale=torch.tensor(1.0/np.maximum(np.diff(s,axis=1).reshape(-1,NF).std(0),1e-3))[:52].to(dev)
class Lab(nn.Module):
    def __init__(self):
        super().__init__(); self.rnn=nn.GRU(104,256,2,batch_first=True,bidirectional=True); self.head=nn.Linear(512,2)
    def forward(self,b):          # b (B,T,52) block of one instrument
        d=torch.zeros_like(b); d[:,1:]=((b[:,1:]-b[:,:-1])*dscale).clamp(-5,5)
        return self.head(self.rnn(torch.cat([b,d],-1))[0])
m=Lab().to(dev); bs=32; ep=float(sys.argv[1]) if len(sys.argv)>1 else 2; nb=int(len(fit)/bs*ep)
opt=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-2); sched=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=nb*(L//CH),pct_start=0.05)
r=np.random.RandomState(0); t0=time.time()
@torch.no_grad()
def pred(XX,idx,sl=slice(0,52)):
    m.eval(); out=np.zeros((len(idx),L,2),np.float32)
    for i in range(0,len(idx),32):
        x=torch.from_numpy(np.asarray(XX[idx[i:i+32]])).to(dev).float()[...,sl]
        with torch.autocast('cuda',dtype=torch.bfloat16): o=torch.cat([m(x[:,c:c+CH]) for c in range(0,L,CH)],1)
        out[i:i+32]=o.float().cpu().numpy()
    return out
for b in range(nb):
    idx=np.sort(r.choice(fit,bs,replace=False)); x=torch.from_numpy(np.asarray(X[idx])).to(dev).float()[...,:52]; y=torch.from_numpy(np.asarray(Y[idx])).to(dev).clamp(-2,2)
    m.train()
    for c in range(0,L,CH):
        with torch.autocast('cuda',dtype=torch.bfloat16): o=m(x[:,c:c+CH])
        yy=y[:,c:c+CH]; loss=((0.2+yy.abs())*(o.float()-yy)**2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); sched.step()
    if b%100==0: print(b,nb,round(loss.item(),4),int(time.time()-t0),flush=True)
idx=sp['v2'][:300]; P=pred(VX,idx); y=np.asarray(VY[idx]); M=np.asarray(VM[idx])
print('labeler on valid: WP scored %.4f | WP all rows %.4f | plain corr %.4f'%(score(y,P,M)[0],score(y,P)[0],np.corrcoef(np.clip(y[...,0],-2,2).ravel(),P[...,0].ravel())[0,1]))
# interior rows only (chunk borders lack context)
pos=np.arange(L)%CH; inner=(pos>400)&(pos<CH-400); print('interior rows WP scored %.4f'%score(y,P,M&inner[None])[0])
P1=pred(VX,idx,slice(52,104)); print('pseudo-labels for i1: std',P1.std((0,1)).round(3),'mean',P1.mean((0,1)).round(3),'frac |p|>1',(np.abs(P1)>1).mean().round(3),'| for i0: std',P.std((0,1)).round(3),'frac |p|>1',(np.abs(P)>1).mean().round(3))
torch.save(dict(sd=m.state_dict(),dscale=dscale.cpu()),'runs/labeler.pt')
