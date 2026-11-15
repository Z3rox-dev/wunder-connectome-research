import numpy as np, torch, torch.nn as nn
from common import *
X,Y=load('train'); sp=splits()
x=np.asarray(X[sp['fit'][:600]][:, ::23]).astype(np.float32).reshape(-1,112); xb=np.asarray(X[sp['hold'][:100]][:, ::23]).astype(np.float32).reshape(-1,112)
def fit(inc,outc,ep=10):
    xa,ya=torch.tensor(x[:,inc]).cuda(),torch.tensor(x[:,outc]).cuda(); xv,yv=torch.tensor(xb[:,inc]).cuda(),torch.tensor(xb[:,outc]).cuda()
    m=nn.Sequential(nn.Linear(len(inc),768),nn.GELU(),nn.Linear(768,768),nn.GELU(),nn.Linear(768,768),nn.GELU(),nn.Linear(768,len(outc))).cuda()
    bs=2048; nb=len(xa)//bs; opt=torch.optim.AdamW(m.parameters(),1e-3); sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=ep*nb)
    for e in range(ep):
        p=torch.randperm(len(xa),device='cuda')
        for i in range(nb):
            j=p[i*bs:(i+1)*bs]; l=((m(xa[j])-ya[j])**2).mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
    with torch.no_grad(): p=m(xv)
    return (1-((p-yv)**2).mean(0)/yv.var(0)).cpu().numpy().round(3)
bp=list(range(0,11)); ap_=list(range(11,22)); bv=list(range(22,33)); av=list(range(33,44))
print('bid v: col0 from other 10 bid v:',fit(bv[1:],bv[:1]),' col5 from others',fit(bv[:5]+bv[6:],[bv[5]]),flush=True)
print('bid v: col0 from ask v (other side):',fit(av,bv[:1]),flush=True)
print('bid p: col0 from other 10 bid p:',fit(bp[1:],bp[:1]),' from ask p only',fit(ap_,bp[:1]),flush=True)
print('bid p col0 from 5 other bid p',fit(bp[1:6],bp[:1]),flush=True)
print('trade dp0 from other dp',fit([45,46,47],[44]),' dv0 from other dv',fit([49,50,51],[48]),flush=True)
print('a-features each from all other features:',[ (c-104, float(fit([i for i in range(112) if i!=c],[c],ep=5)[0])) for c in range(104,112)],flush=True)
