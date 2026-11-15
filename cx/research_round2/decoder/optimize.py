"""V1-only optimization of positive, symmetry-constrained rational decoder.
Candidates predeclared; no V2 data opened until selected models are saved.
Compare nonlinear head with independently selected affine-only comparator.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT']:os.environ[k]='1'
import json,math,time,copy,hashlib
from pathlib import Path
import numpy as np,torch
from torch import nn
OUT=Path(__file__).resolve().parent;ROOT=Path('/workspace/cx');torch.set_num_threads(1)
STEPS=300;BATCH=8192

class Decoder(nn.Module):
 def __init__(self,m1,m0,kind='affine'):
  super().__init__();self.kind=kind;self.register_buffer('m1',torch.as_tensor(m1));self.register_buffer('m0',torch.as_tensor(m0))
  self.register_buffer('rev',torch.tensor(list(range(14,-1,-1))+list(range(39,14,-1))))
  mix=np.repeat(np.array([.65,.50,.40,.45],np.float32)[:,None],40,axis=1);mix[:,15:]=1-mix[:,15:];self.register_buffer('mix',torch.tensor(mix))
  self.gain=nn.Parameter(torch.zeros(4,2));self.bias=nn.Parameter(torch.zeros(4,2))
  if kind!='affine':self.num=nn.Parameter(torch.zeros(16,40));self.den=nn.Parameter(torch.zeros(16,40))
 def tables(self):
  if self.kind=='affine':return None
  odd=(self.num-self.num[:,self.rev])*.5;even=(self.den+self.den[:,self.rev])*.5
  return .30*torch.tanh(odd),torch.exp(.50*torch.tanh(even))
 def forward(self,p,r,s,affine=True):
  m1=self.m1[r];m0=self.m0[r]
  if self.kind!='affine':
   num,den=self.tables();c=r*4+(s if self.kind=='spread' else 0);d=den[c,None,:]
   m1=(m1+num[c,None,:]*self.mix[r,None,:]*m0)*d;m0=m0*d
  pred=(p[...,:15]*m1[...,:15]).sum(-1)/((p[...,:15]*m0[...,:15]).sum(-1)+1e-4)
  pred=pred+(p[...,15:]*m1[...,15:]).sum(-1)/((p[...,15:]*m0[...,15:]).sum(-1)+1e-4)
  if affine:pred=pred*torch.exp(.4*torch.tanh(self.gain[r]))+.30*torch.tanh(self.bias[r])
  return pred
 def penalty(self):
  reg=(self.gain.square().mean()+self.bias.square().mean())
  if self.kind!='affine':reg=reg+self.num.square().mean()+self.den.square().mean()
  return reg

def normalize(p):
 p=np.asarray(p,dtype=np.float32).copy();p[...,:15]/=p[...,:15].sum(-1,keepdims=True);p[...,15:]/=p[...,15:].sum(-1,keepdims=True);return p

def loss_corr(p,y,importance):
 p=p.clamp(-2,2);w=y.abs()*importance[:,None];sw=w.sum(0);ym=(w*y).sum(0)/sw;pm=(w*p).sum(0)/sw
 yc=y-ym;pc=p-pm;cor=(w*yc*pc).sum(0)/torch.sqrt((w*yc.square()).sum(0)*(w*pc.square()).sum(0)+1e-12)
 return 1-cor.mean()+.01*((w*(p-y).square()).sum(0)/sw).mean()

def metric(y,p,importance=None):
 y=np.clip(np.asarray(y,np.float32),-2,2).astype(np.float64);p=np.clip(np.asarray(p,np.float32),-2,2).astype(np.float64);w=np.abs(y)
 if importance is not None:w*=np.asarray(importance)[:,None]
 sw=w.sum(0);yc=y-(w*y).sum(0)/sw;pc=p-(w*p).sum(0)/sw
 vals=(w*yc*pc).sum(0)/np.sqrt((w*yc*yc).sum(0)*(w*pc*pc).sum(0));return dict(mean=float(vals.mean()),targets=vals.tolist())

def predict(model,p,r,s):
 out=np.empty((len(p),2),np.float32)
 with torch.inference_mode():
  for a in range(0,len(p),16384):
   b=min(a+16384,len(p));out[a:b]=model(torch.from_numpy(normalize(p[a:b])),torch.as_tensor(r[a:b],dtype=torch.long),torch.as_tensor(s[a:b],dtype=torch.long)).numpy()
 return out

def fit(kind,lam,p,r,s,y,imp,ids,seed=73023):
 z=np.load(OUT/'base_tables.npz');model=Decoder(z['m1'],z['m0'],kind);opt=torch.optim.Adam(model.parameters(),lr=.035);rng=np.random.RandomState(seed)
 pp=torch.from_numpy(normalize(p[ids]));rr=torch.tensor(r[ids],dtype=torch.long);ss=torch.tensor(s[ids],dtype=torch.long);yy=torch.from_numpy(np.clip(y[ids],-2,2));ww=torch.from_numpy(imp[ids])
 for step in range(STEPS):
  rows=torch.from_numpy(rng.randint(len(ids),size=BATCH));pred=model(pp[rows],rr[rows],ss[rows]);loss=loss_corr(pred,yy[rows],ww[rows])+lam*model.penalty()
  opt.zero_grad();loss.backward();opt.step()
  for group in opt.param_groups:group['lr']=.003+.032*.5*(1+math.cos(math.pi*(step+1)/STEPS))
 assert all(torch.isfinite(t).all() for t in model.state_dict().values())
 return model

def stats(y,p,seq,unique):
 y=np.clip(y,-2,2).astype(np.float64);p=np.clip(p,-2,2).astype(np.float64);w=np.abs(y);out=[]
 for q in unique:
  m=seq==q;a=w[m];b=y[m];c=p[m]
  out.append(np.stack([a.sum(0),(a*b).sum(0),(a*c).sum(0),(a*b*b).sum(0),(a*c*c).sum(0),(a*b*c).sum(0)]))
 return np.array(out)
def score_stats(t):
 w,sy,sp,syy,spp,syp=np.moveaxis(t,-2,0);return ((syp-sy*sp/w)/np.sqrt(np.maximum((syy-sy*sy/w)*(spp-sp*sp/w),1e-30))).mean(-1)
def bootstrap(a,b,n=2000):
 rng=np.random.RandomState(73022);delta=[]
 for _ in range(n):
  ids=rng.randint(len(a),size=len(a));delta.append(float(score_stats(a[ids].sum(0))-score_stats(b[ids].sum(0))))
 return dict(mean=float(np.mean(delta)),ci95=np.quantile(delta,[.025,.975]).tolist(),fraction_positive=float(np.mean(np.array(delta)>0)),draws=n)

def main():
 start=time.time();pre=json.loads((OUT/'precommit.json').read_text());z=np.load(OUT/'base_tables.npz');p=np.load(OUT/'v1_p.npy',mmap_mode='r');d=np.load(OUT/'v1_metadata.npz');y=d['y'];r=d['r'];s=d['spread'];seq=d['seq']
 vm=np.load(ROOT/'data/valid_m.npy',mmap_mode='r');counts=np.bincount(seq,minlength=len(vm));imp=np.array([vm[q,99:].sum()/max(counts[q],1) for q in range(len(vm))],np.float32)[seq]
 tr=np.flatnonzero(np.isin(seq,pre['inner_fit']));va=np.flatnonzero(np.isin(seq,pre['inner_select']));rows=[];choices={}
 base=Decoder(z['m1'],z['m0']);pb=predict(base,p[va],r[va],s[va]);base_sc=metric(y[va],pb,imp[va]);print('inner_base',base_sc,flush=True)
 for kind,lams in [('affine',[.001,.01]),('regime',[.01,.1]),('spread',[.01,.1])]:
  for lam in lams:
   model=fit(kind,lam,p,r,s,y,imp,tr);pred=predict(model,p[va],r[va],s[va]);sc=metric(y[va],pred,imp[va]);row=dict(kind=kind,lambda_=lam,inner_score=sc,delta_base=sc['mean']-base_sc['mean']);rows.append(row)
   key='affine' if kind=='affine' else 'nonlinear'
   if key not in choices or sc['mean']>choices[key]['inner_score']['mean']:choices[key]=row
   print('candidate',row,'seconds',round(time.time()-start),flush=True)
 (OUT/'selection.json').write_text(json.dumps(dict(base_inner=base_sc,candidates=rows,selected=choices,steps=STEPS,batch=BATCH,selection_only='V1',v1_row_importance='number official scored rows / sampled rows per sequence'),indent=2)+'\n')
 models={'base':base}
 for label,row in choices.items():
  model=fit(row['kind'],row['lambda_'],p,r,s,y,imp,np.arange(len(p)));models[label]=model
  torch.save(dict(state=model.state_dict(),kind=model.kind,selection=row,checkpoint_sha256=pre['checkpoint_sha256']),OUT/f'{label}_decoder.pt')
 # V2 is first opened after both chosen models have been frozen on disk.
 p2=np.load(OUT/'v2_p.npy',mmap_mode='r');d2=np.load(OUT/'v2_metadata.npz');y2=d2['y'];r2=d2['r'];s2=d2['spread'];q2=d2['seq'];unique=d2['sequence_ids'];res={};st={}
 for label,model in models.items():
  pr=predict(model,p2,r2,s2);np.save(OUT/f'v2_{label}_pred.npy',pr);st[label]=stats(y2,pr,q2,unique)
  res[label]=dict(global_score=metric(y2,pr),side_a=metric(y2[r2<3],pr[r2<3]),by_regime={str(k):metric(y2[r2==k],pr[r2==k]) for k in range(4)})
  print('V2',label,res[label],flush=True)
 out=dict(results=res,nonlinear_minus_affine=bootstrap(st['nonlinear'],st['affine']),nonlinear_minus_base=bootstrap(st['nonlinear'],st['base']),
 affine_minus_base=bootstrap(st['affine'],st['base']),selected=choices,seconds=time.time()-start,rows=len(y2),sequences=len(unique),
 caveats=['single fixed seed checkpoint','V1 seen by frozen backbone; V2 historically explored elsewhere','bootstrap conditional on frozen candidates, no leaderboard claim','bf16 inference and float16 probability cache'],
 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 np.savez(OUT/'v2_sequence_moments.npz',sequence=unique,**st)
 (OUT/'results.json').write_text(json.dumps(out,indent=2)+'\n');print('DONE',json.dumps(out),flush=True)
if __name__=='__main__':main()
