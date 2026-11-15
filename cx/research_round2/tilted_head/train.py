"""Matched independent-head experiment: ordinary CE vs per-target tilted CE.
Reuses frozen Train-only LE8TM cache; no teacher; selection V1inner only.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT']:os.environ[k]='1'
import sys,json,math,time,hashlib
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
ROOT=Path('/workspace/cx');CACHE=ROOT/'research_round2/joint_head';OUT=Path(__file__).resolve().parent
DEVICE='cuda';EPS=1e-4;EPOCHS=[0,1,2,4,8,12,20];ALPHAS=[0.,.1,.25,.5,1.];SEEDS=[701,1701]
EDGES=np.array([-1.9,-1.4,-1.,-.7,-.45,-.2,-1e-6,1e-6,.2,.45,.7,1.,1.4,1.9],np.float32)
torch.set_num_threads(1)

def score(y,p,rw):
 y=np.clip(np.asarray(y,np.float32),-2,2).astype(np.float64);p=np.clip(np.asarray(p,np.float32),-2,2).astype(np.float64);w=np.abs(y)*np.asarray(rw,np.float64)[:,None];sw=w.sum(0)
 yc=y-(w*y).sum(0)/sw;pc=p-(w*p).sum(0)/sw;return float(((w*yc*pc).sum(0)/np.sqrt((w*yc*yc).sum(0)*(w*pc*pc).sum(0))).mean())
def moments(y,p,rw):
 y=np.clip(y,-2,2).astype(np.float64);p=np.clip(p,-2,2).astype(np.float64);w=np.abs(y)*np.asarray(rw,np.float64)[...,None]
 return np.stack([w.sum(-2),(w*y).sum(-2),(w*p).sum(-2),(w*y*y).sum(-2),(w*p*p).sum(-2),(w*y*p).sum(-2)],-1)
def moment_score(s):
 a,b,c,d,e,f=s.T;return float(((f-b*c/a)/np.sqrt(np.maximum((d-b*b/a)*(e-c*c/a),1e-30))).mean())
class Head(nn.Module):
 def __init__(self,kind,m1,m0):
  super().__init__();self.kind=kind;self.register_buffer('m1',torch.as_tensor(m1));self.register_buffer('m0',torch.as_tensor(m0));self.w=nn.Parameter(torch.zeros(4,192,30));self.b=nn.Parameter(torch.zeros(4,30))
 def forward(self,h,lg,r):
  res=torch.empty((len(h),30),device=h.device)
  for k in range(4):
   idx=torch.where(r==k)[0]
   if len(idx):res[idx]=h[idx]@self.w[k]+self.b[k]
  logits=lg+res.view(-1,2,15)
  if self.kind=='tilted':
   logits=logits+torch.log(self.m0+EPS);q=logits.softmax(-1);p=(q*(self.m1/(self.m0+EPS))).sum(-1)
  else:
   q=logits.softmax(-1);p=(q*self.m1).sum(-1)/((q*self.m0).sum(-1)+EPS)
  return p,logits

def objective(model,a,ix):
 y=a['y'][ix];rw=a['rw'][ix];p,lg=model(a['h'][ix],a['lg'][ix],a['r'][ix]);p=p.clamp(-2,2);w=y.abs()*rw[:,None];sw=w.sum(0).clamp_min(1e-8)
 yc=y-(w*y).sum(0)/sw;pc=p-(w*p).sum(0)/sw;rho=(w*yc*pc).sum(0)/torch.sqrt((w*yc.square()).sum(0)*(w*pc.square()).sum(0)+1e-8)
 mse=(w*(p-y).square()).sum(0)/sw;ce=F.cross_entropy(lg.reshape(-1,15),a['yb'][ix].reshape(-1),reduction='none').view(-1,2)
 if model.kind=='tilted':ce=(ce*w).sum(0)/sw
 else:ce=(ce*rw[:,None]).sum(0)/rw.sum()
 return (1-rho).mean()+.1*mse.mean()+.35*ce.sum()+.001*model.w.square().sum()/4
@torch.no_grad()
def predict(m,a,ix):
 out=[]
 for j in range(0,len(ix),8192):
  k=torch.as_tensor(ix[j:j+8192],device=DEVICE);out.append(m(a['h'][k],a['lg'][k],a['r'][k])[0].cpu().numpy())
 return np.concatenate(out)

def main():
 torch.cuda.set_per_process_memory_fraction(.08);start=time.time();meta=json.loads((CACHE/'cache_ready.json').read_text());ck=torch.load(meta['backbone'],map_location='cpu',weights_only=False);m1=ck['sd']['m1'].numpy();m0=ck['sd']['m0'].numpy()
 raw={k:np.load(CACHE/f'{k}.npy',mmap_mode='r') for k in ['h','logits','pred','y','weight','regime','split','seq']};K=raw['weight'].shape[1];split=np.repeat(raw['split'],K);reg=np.repeat(raw['regime'],K).astype(np.int64);rw=np.asarray(raw['weight']).reshape(-1).copy()
 ids=np.flatnonzero((split<=2)&(rw>0));local_split=split[ids];fit=np.flatnonzero(local_split<=1);tune=np.flatnonzero(local_split==2)
 y=np.clip(np.asarray(raw['y']).reshape(-1,2)[ids],-2,2);lg=np.asarray(raw['logits']).reshape(-1,2,15)[ids].astype(np.float32);h=np.asarray(raw['h']).reshape(-1,192)[ids].astype(np.float32);mu=h[fit].mean(0);sd=h[fit].std(0).clip(.05);h=np.clip((h-mu)/sd,-8,8)
 w=rw[ids].copy();w[local_split==1]*=3;w/=w[fit].mean()
 a={k:torch.tensor(v,device=DEVICE) for k,v in dict(h=h,lg=lg,y=y,r=reg[ids],rw=w,yb=np.searchsorted(EDGES,y,side='left')).items()}
 normal=Head('ordinary',m1,m0).to(DEVICE);tilt=Head('tilted',m1,m0).to(DEVICE);b0=predict(normal,a,np.arange(len(ids)));b1=predict(tilt,a,np.arange(len(ids)));err=float(np.max(np.abs(b0-b1)));assert err<1e-6,err
 manifest=dict(backbone=meta['backbone'],backbone_sha256=meta['backbone_sha256'],cache=str(CACHE),fit_train_sequences=512,fit_v1_sequences=624,tune_v1_sequences=312,
 variants=['ordinary CE + weighted-ratio decoder','per-target abs(y) CE + plain mean of tilted q'],capacity='identical residual4x192x30 +4x30=23160 parameters',epochs=EPOCHS,alphas=ALPHAS,seeds=SEEDS,
 optimizer='AdamW lr.001 wd.1, batch4096, same per-seed permutations',objective='1-WP+.1 weightedMSE+.35 sum(2 normalized CE)+.001 sum(W^2)/4',
 init_parity_max_abs=err,epsilon='qinit softmax(oldlogits+log(m0+1e-4)); centers m1/(m0+1e-4); matches old ratio exactly. True abs(y) weights, zeros remain zero.',
 selection='V1inner tune only. No V2 opened/scored until selected weights saved. Full V2 only if tilted selected positive.',
 note='Exploratory research after older V2 experiments; V1inner disjoint from backbone train.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (OUT/'precommit.json').write_text(json.dumps(manifest,indent=2)+'\n');np.savez(OUT/'tables.npz',m1=m1,m0=m0,h_mu=mu,h_sd=sd)
 selections={};states={};hist={};base_score=score(y[tune],b0[tune],rw[ids][tune]);print('BASE',base_score,'initparity',err,flush=True)
 for kind in ['ordinary','tilted']:
  accum={ep:[] for ep in EPOCHS};snap={}
  for seed in SEEDS:
   torch.manual_seed(seed);model=Head(kind,m1,m0).to(DEVICE);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.1)
   for ep in range(21):
    if ep:
     perm=torch.as_tensor(fit,device=DEVICE)[torch.randperm(len(fit),device=DEVICE)]
     for j in range(0,len(fit),4096):
      ix=perm[j:j+4096];loss=objective(model,a,ix);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
    if ep in EPOCHS:
     p=predict(model,a,tune);accum[ep].append(p);snap[seed,ep]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};print(kind,seed,ep,score(y[tune],p,rw[ids][tune]),'sec',round(time.time()-start),flush=True)
  candidates=[]
  for ep in EPOCHS:
   p=np.mean(accum[ep],0)
   for alpha in ALPHAS:candidates.append(dict(epoch=ep,alpha=alpha,score=score(y[tune],(1-alpha)*b0[tune]+alpha*p,rw[ids][tune])))
  best=max(candidates,key=lambda z:(z['score'],-z['alpha'],-z['epoch']));selections[kind]=best;states[kind]=[snap[seed,best['epoch']] for seed in SEEDS];hist[kind]=candidates;print('SELECTED',kind,best,flush=True)
 selection=dict(base_tune=base_score,selections=selections,history=hist,manifest=manifest,seconds=time.time()-start,gpu_peak_bytes=torch.cuda.max_memory_allocated())
 (OUT/'selection.json').write_text(json.dumps(selection,indent=2)+'\n');torch.save(dict(states=states,selection=selection),OUT/'selected.pt')
 print('DONE selected_tilt_gain',selections['tilted']['score']-base_score,'seconds',time.time()-start,flush=True)
if __name__=='__main__':main()
