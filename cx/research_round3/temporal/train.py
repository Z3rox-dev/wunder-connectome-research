"""Event-state attention versus exactly matched row-lag attention and current MLP."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):os.environ[n]='1'
import sys,json,time,math,hashlib
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
ROOT=Path('/workspace/cx');OUT=Path(__file__).resolve().parent;CACHE=ROOT/'research_round2/joint_head'
DEVICE='cuda';SEEDS=[73103,74103];EPOCHS=[0,1,2,4,8,12,20];ALPHAS=[0.,.1,.25,.5,1.]
EDGES=np.array([-1.9,-1.4,-1.,-.7,-.45,-.2,-1e-6,1e-6,.2,.45,.7,1.,1.4,1.9],np.float32)

def score(y,p,rw):
 y=np.clip(np.asarray(y,np.float32),-2,2).astype(np.float64);p=np.clip(np.asarray(p,np.float32),-2,2).astype(np.float64);w=np.abs(y)*np.asarray(rw,np.float64)[:,None];sw=w.sum(0)
 yc=y-(w*y).sum(0)/sw;pc=p-(w*p).sum(0)/sw
 return float(((w*yc*pc).sum(0)/np.sqrt((w*yc*yc).sum(0)*(w*pc*pc).sum(0))).mean())

class Residual(nn.Module):
 def __init__(self,kind,m1,m0):
  super().__init__();self.kind=kind;self.register_buffer('m1',torch.as_tensor(m1));self.register_buffer('m0',torch.as_tensor(m0))
  if kind=='current':self.mlp=nn.Sequential(nn.Linear(196,112),nn.GELU(),nn.Linear(112,30))
  else:
   self.q=nn.Linear(196,32);self.k=nn.Linear(33,32);self.v=nn.Linear(33,32);self.pos=nn.Parameter(torch.zeros(8))
   self.mlp=nn.Sequential(nn.Linear(228,64),nn.GELU(),nn.Linear(64,30))
  nn.init.zeros_(self.mlp[-1].weight);nn.init.zeros_(self.mlp[-1].bias)
 def forward(self,h,lg,r,mem=None,age=None,valid=None):
  z=torch.cat([h,F.one_hot(r,4).to(h.dtype)],-1)
  if self.kind!='current':
   tokens=torch.cat([mem,age[...,None]],-1);q=self.q(z);key=self.k(tokens);value=self.v(tokens)
   energy=(q[:,None]*key).sum(-1)/math.sqrt(32)+self.pos
   energy=energy.masked_fill(~valid,-1e4);p=energy.softmax(-1)*valid
   p=p/p.sum(-1,keepdim=True).clamp_min(1e-8);ctx=(p[...,None]*value).sum(1)
   z=torch.cat([z,ctx],-1)
  delta=self.mlp(z).view(-1,2,15);logits=lg+delta;pr=logits.softmax(-1)
  pred=(pr*self.m1).sum(-1)/((pr*self.m0).sum(-1)+1e-4)
  return pred,logits,delta

def call(model,a,ix):
 mode=0 if model.kind=='event' else 1
 return model(a['h'][ix],a['lg'][ix],a['r'][ix],a['memory'][ix,mode],a['ages'][ix,mode],a['valid'][ix,mode])

def objective(model,a,ix):
 y=a['y'][ix];rw=a['rw'][ix];p,lg,res=call(model,a,ix);p=p.clamp(-2,2);w=y.abs()*rw[:,None];sw=w.sum(0).clamp_min(1e-8)
 yc=y-(w*y).sum(0)/sw;pc=p-(w*p).sum(0)/sw;rho=(w*yc*pc).sum(0)/torch.sqrt((w*yc.square()).sum(0)*(w*pc.square()).sum(0)+1e-8)
 mse=(w*(p-y).square()).sum(0)/sw
 ce=F.cross_entropy(lg.reshape(-1,15),a['yb'][ix].reshape(-1),reduction='none').view(-1,2)
 ce=(ce*rw[:,None]).sum(0)/rw.sum()
 return (1-rho).mean()+.1*mse.mean()+.35*ce.sum()+.001*res.square().mean()

@torch.no_grad()
def predict(model,a,ix):
 out=[]
 for i in range(0,len(ix),4096):
  j=torch.as_tensor(ix[i:i+4096],device=DEVICE);out.append(call(model,a,j)[0].cpu().numpy())
 return np.concatenate(out)

def main():
 start=time.time();torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.115)
 proj=np.load(OUT/'projection.npz');ids=proj['source_indices'];meta=json.loads((CACHE/'cache_ready.json').read_text());ck=torch.load(meta['backbone'],map_location='cpu',weights_only=False);m1=ck['sd']['m1'].numpy();m0=ck['sd']['m0'].numpy()
 raw={n:np.load(CACHE/f'{n}.npy',mmap_mode='r') for n in ['h','logits','y','weight','regime','split','seq']};K=160
 split=np.repeat(raw['split'][ids],K);fit=np.flatnonzero(split<=1);tune=np.flatnonzero(split==2);y=np.clip(np.asarray(raw['y'][ids],np.float32).reshape(-1,2),-2,2)
 h=np.asarray(raw['h'][ids],np.float32).reshape(-1,192);h=np.clip((h-proj['mu'])/proj['sd'],-8,8)
 rw=np.asarray(raw['weight'][ids],np.float32).reshape(-1).copy();w=rw.copy();w[split==1]*=3;w/=w[fit].mean()
 vals=dict(h=h,lg=np.asarray(raw['logits'][ids],np.float32).reshape(-1,2,15),y=y,r=np.repeat(raw['regime'][ids].astype(np.int64),K),rw=w,yb=np.searchsorted(EDGES,y,side='left'))
 vals.update({n:np.asarray(np.load(OUT/f'{n}.npy',mmap_mode='r')).reshape((-1,2,8,32) if n=='memory' else (-1,2,8)) for n in ['memory','ages','valid']})
 a={k:torch.as_tensor(v,device=DEVICE) for k,v in vals.items()}
 a['memory']=a['memory'].float();a['ages']=a['ages'].float()
 normal=Residual('current',m1,m0).to(DEVICE);b0=predict(normal,a,tune);base_score=score(y[tune],b0,rw[tune]);print('BASE',base_score,'gpu_bytes',torch.cuda.memory_allocated(),flush=True)
 selections={};states={};hist={};selected_predictions={};capacities={};byseed={}
 for kind in ['current','row','event']:
  accum={ep:[] for ep in EPOCHS};snap={};byseed[kind]={}
  for seed in SEEDS:
   torch.manual_seed(seed);model=Residual(kind,m1,m0).to(DEVICE);capacities[kind]=sum(p.numel() for p in model.parameters());opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.1)
   generator=torch.Generator(device=DEVICE).manual_seed(seed+99);byseed[kind][seed]=[]
   for ep in range(21):
    if ep:
     perm=torch.as_tensor(fit,device=DEVICE)[torch.randperm(len(fit),device=DEVICE,generator=generator)]
     for j in range(0,len(fit),4096):
      ix=perm[j:j+4096];loss=objective(model,a,ix);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
    if ep in EPOCHS:
     pred=predict(model,a,tune);accum[ep].append(pred);snap[seed,ep]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
     sc=score(y[tune],pred,rw[tune]);byseed[kind][seed].append({'epoch':ep,'score':sc});print(kind,seed,ep,sc,'sec',round(time.time()-start,1),flush=True)
  candidates=[]
  for ep in EPOCHS:
   pred=np.mean(accum[ep],0)
   for alpha in ALPHAS:
    blended=(1-alpha)*b0+alpha*pred;candidates.append({'epoch':ep,'alpha':alpha,'score':score(y[tune],blended,rw[tune])})
  best=max(candidates,key=lambda z:(z['score'],-z['alpha'],-z['epoch']));selections[kind]=best;states[kind]=[snap[seed,best['epoch']] for seed in SEEDS];hist[kind]=candidates
  selected_predictions[kind]=(1-best['alpha'])*b0+best['alpha']*np.mean(accum[best['epoch']],0)
  print('SELECTED',kind,best,flush=True)
 result={'base_tune':base_score,'selections':selections,'candidates':hist,'per_seed_unblended':byseed,'parameter_counts':capacities,'seconds':time.time()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'no_new_V2_reads':True,'criterion_met':selections['event']['score']>max(selections['row']['score'],selections['current']['score'],base_score)}
 (OUT/'selection.json').write_text(json.dumps(result,indent=2)+'\n');torch.save({'states':states,'selection':result},OUT/'selected.pt')
 np.savez(OUT/'tune_predictions.npz',**selected_predictions,base=b0,y=y[tune],rw=rw[tune],regime=vals['r'][tune],seq=np.repeat(raw['seq'][ids],K)[tune])
 print('DONE',json.dumps({k:v for k,v in result.items() if k not in ['candidates','per_seed_unblended']}),flush=True)
if __name__=='__main__':main()
