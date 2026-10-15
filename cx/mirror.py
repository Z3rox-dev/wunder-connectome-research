"""Search for a buy/sell mirror map P on the anonymised features: find block-linear P with f(Px) = swap(f(x)) for the
frozen model f, P∘P = I.  If it exists it is a label-swapping symmetry usable as augmentation."""
import numpy as np, torch, sys
from common import *
torch.manual_seed(0); dev='cuda'
X,Y=load('train'); sp=splits(); PM=np.load(D+'train_pm.npy',mmap_mode='r')
ck=torch.load('runs/W4.pt',weights_only=False); f=Net(ck['dscale'],**ck['cfg']).to(dev); f.load_state_dict(ck['sd']); f.train()   # train mode: cudnn RNN backward
for p in f.parameters(): p.requires_grad_(False)
blocks=[(0,22),(22,44),(44,48),(48,52),(52,74),(74,96),(96,100),(100,104)]; AF=[104,105,108]   # a0,a1,a4 may flip; a2,a3,a5,a6,a7 are kept as they are
Ps=torch.nn.ParameterList([torch.nn.Parameter(0.01*torch.randn(b-a,b-a,device=dev)) for a,b in blocks]+[torch.nn.Parameter(-torch.eye(3,device=dev))]); bias=torch.nn.Parameter(torch.zeros(112,device=dev)); bmask=torch.ones(112,device=dev); bmask[[106,107,109,110,111]]=0
def apply(x):
    o=torch.cat([x[...,a:b]@P.T for (a,b),P in zip(blocks,Ps[:-1])]+[x[...,104:]],-1)
    idx=torch.tensor(AF,device=x.device); o=o.index_copy(-1,idx,x[...,AF]@Ps[-1].T)
    return o+bias*bmask
def cov(z):
    z=z.reshape(-1,z.shape[-1]); z=z-z.mean(0); return z.T@z/len(z)
opt=torch.optim.Adam(list(Ps)+[bias],3e-3); fit=sp['fit']; r=np.random.RandomState(0); T=1500
for it in range(2501):
    idx=np.sort(r.choice(fit,24,replace=False)); s=r.randint(0,L-T)
    x=torch.from_numpy(np.asarray(X[idx][:,s:s+T])).to(dev).float()
    with torch.no_grad(): tgt=f(x)[0][...,:2].flip(-1)
    px=apply(x); out=f(px)[0][...,:2]
    cons=((out[:,200:]-tgt[:,200:])**2).mean()
    inv=((apply(px)-x)**2).mean()
    # distribution match: per-feature mean/std of Px equal to x
    dm=((px.mean((0,1))-x.mean((0,1)))**2).mean()+((px.std((0,1))-x.std((0,1)))**2).mean()
    xs=x[:,::7]; cm=sum(((cov(apply(xs)[...,a:b])-cov(xs[...,a:b]))**2).mean() for a,b in blocks)
    loss=cons+3.0*inv+1.0*dm+3.0*cm; opt.zero_grad(); loss.backward(); opt.step()
    if it%250==0:
        a=out[:,200:].reshape(-1,2); b=tgt[:,200:].reshape(-1,2); c=[torch.corrcoef(torch.stack([a[:,k],b[:,k]]))[0,1].item() for k in range(2)]
        print(it,'cons %.4f inv %.4f dm %.4f'%(cons.item(),inv.item(),dm.item()),'corr f(Px) vs swap f(x)',np.round(c,3),flush=True)
M=torch.zeros(112,112)
for (a,b),P in zip(blocks,Ps[:-1]): M[a:b,a:b]=P.detach().cpu()
for i in (106,107,109,110,111): M[i,i]=1.0
for i,ai in enumerate(AF):
    for j,aj in enumerate(AF): M[ai,aj]=Ps[-1][i,j].item()
torch.save(dict(M=M,bias=(bias*bmask).detach().cpu()),'runs/mirror.pt'); print('involution error of M', (M@M-torch.eye(112)).abs().max().item())
np.set_printoptions(linewidth=250,precision=2,suppress=True)
print('P block i0 dp:\n',Ps[2].detach().cpu().numpy()); print('P block a0,a1,a4:\n',Ps[8].detach().cpu().numpy())
P0=Ps[0].detach().cpu().numpy(); print('i0 p block: |P| row max',np.abs(P0).max(1).round(2),'argmax',np.abs(P0).argmax(1))
# honest check with LABELS on held-out sequences: score of f(Px) against swapped labels vs f(x) against labels
f.eval(); idx=sp['hold'][:200]; x=torch.from_numpy(np.asarray(X[idx])).to(dev).float(); y=np.asarray(Y[idx]); w=np.asarray(PM[idx]).astype(np.float32)
with torch.no_grad():
    a=torch.cat([f(x[i:i+50])[0][...,:2] for i in range(0,200,50)]).cpu().numpy(); b=torch.cat([f(apply(x[i:i+50]))[0][...,:2] for i in range(0,200,50)]).cpu().numpy()
print('label check (hold, pm-weighted): f(x) vs y %.4f | f(Px) vs swapped y %.4f | f(Px) vs unswapped y %.4f'%(score(y,a,w)[0],score(y[...,::-1].copy(),b,w)[0],score(y,b,w)[0]))
