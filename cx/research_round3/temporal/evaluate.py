"""Full-row V2 confirmation of frozen V1 choices, no model selection here."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):os.environ[n]='1'
os.environ['CX_FASTSCAN']='1'
import sys,json,time,hashlib
from pathlib import Path
import numpy as np,torch
ROOT=Path('/workspace/cx');OUT=Path(__file__).resolve().parent;CACHE=ROOT/'research_round2/joint_head'
sys.path[:0]=[str(OUT),str(ROOT)]
from common import Net,load
from train import Residual
LAGS=np.array([0,1,2,4,8,16,32,64])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def route(x,c):
 x=x[:99].astype(np.float64);d=np.abs(np.diff(x,axis=0));f=np.r_[x.mean(0),x.std(0),d.mean(0),(d>1e-6).mean(0)]
 return int(np.argmax((f-c['mu'])/c['sd']@c['coef'].T+c['b']))
def moment(y,p):
 y=np.clip(y,-2,2).astype(np.float64);p=np.clip(p,-2,2).astype(np.float64);w=abs(y)
 return np.stack([w.sum(0),(w*y).sum(0),(w*p).sum(0),(w*y*y).sum(0),(w*p*p).sum(0),(w*y*p).sum(0)],-1)
def ms(s):
 a,b,c,d,e,f=s.T;return float(((f-b*c/a)/np.sqrt(np.maximum((d-b*b/a)*(e-c*c/a),1e-30))).mean())
def gather(pc,events,rows,mode):
 if mode=='event':
  ei=np.searchsorted(events,rows,side='right')[:,None]-1-np.arange(8)[None];valid=ei>=0;idx=events[ei.clip(0)] if len(events) else np.zeros_like(ei)
 else:idx=rows[:,None]-LAGS[None];valid=idx>=0
 idx=idx.clip(0);mem=pc[idx].copy();mem[~valid]=0;age=np.where(valid,np.log1p(np.maximum(rows[:,None]-idx,0))/8,0)
 return mem.astype(np.float16).astype(np.float32),age.astype(np.float16).astype(np.float32),valid

def main():
 if (OUT/'full_v2_results.json').exists():raise RuntimeError('V2 already evaluated; no silent rerun')
 torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.10)
 archive=torch.load(OUT/'selected.pt',map_location='cpu',weights_only=False);sel=archive['selection'];assert sel['criterion_met']
 lock=json.loads((OUT/'selection_lock.json').read_text())
 for name,value in lock['sha256'].items():assert sha(OUT/name)==value,(name,'changed since lock')
 meta=json.loads((CACHE/'cache_ready.json').read_text());assert sha(meta['backbone'])==meta['backbone_sha256'];ck=torch.load(meta['backbone'],map_location='cpu',weights_only=False)
 model=Net(ck['dscale'],**ck['cfg']).cuda().eval();model.load_state_dict(ck['sd']);model.requires_grad_(False)
 m1=ck['sd']['m1'].numpy();m0=ck['sd']['m0'].numpy();heads={}
 for kind in ['current','row','event']:
  heads[kind]=[]
  for s in archive['states'][kind]:
   h=Residual(kind,m1,m0).cuda().eval();h.load_state_dict(s);heads[kind].append(h)
 base=Residual('current',m1,m0).cuda().eval()
 proj=np.load(OUT/'projection.npz');mu=proj['mu'];sd=proj['sd'];basis=proj['basis'];mt=torch.tensor(mu,device='cuda');st=torch.tensor(sd,device='cuda');bt=torch.tensor(basis,device='cuda')
 X,Y=load('valid');M=np.load(ROOT/'data/valid_m.npy',mmap_mode='r');ids=np.asarray(meta['v2']);clf=np.load(ROOT/'runs/regime_clf.npz');reg=np.array([route(np.asarray(X[i,:99]),clf) for i in ids]);units=np.load(ROOT/'data/valid_unit.npy');true_reg=abs(units[ids,None]-np.array([.125,.241,.469,.657])).argmin(1)
 names=['native','base','current','row','event'];stats=np.zeros((len(names),len(ids),2,6),np.float64);start=time.time();store={n:[] for n in names if n!='native'};seq_store=[];row_store=[];initmax=0.;scorecount=0
 with torch.inference_mode():
  for b in range(0,len(ids),8):
   bid=ids[b:b+8];xx=np.asarray(X[bid],np.float32);state=None;hh=[];ll=[];pp=[];pcc=[]
   for t in range(0,20000,1000):
    with torch.autocast('cuda',dtype=torch.bfloat16):out,state=model(torch.from_numpy(xx[:,t:t+1000]).cuda(),state)
    hs=model.last_o.float();hh.append(hs.half().cpu().numpy());ll.append(out[...,2:].float().half().cpu().numpy());pp.append(out[...,:2].float().cpu().numpy())
    pcc.append((((hs-mt)/st)@bt).cpu().numpy())
   hh=np.concatenate(hh,1);ll=np.concatenate(ll,1);pp=np.concatenate(pp,1);pcc=np.concatenate(pcc,1)
   for j,seq in enumerate(bid):
    rows=np.flatnonzero(M[seq]);rows=rows[rows>=99];scorecount+=len(rows);yy=np.asarray(Y[seq,rows],np.float32);events=np.flatnonzero(xx[j,:,110]<-5)
    hnorm=np.clip((hh[j,rows].astype(np.float32)-mu)/sd,-8,8);ht=torch.tensor(hnorm,device='cuda');lgt=torch.tensor(ll[j,rows].astype(np.float32).reshape(-1,2,15),device='cuda');rt=torch.full((len(rows),),int(reg[b+j]),dtype=torch.long,device='cuda')
    pred={'native':pp[j,rows],'base':base(ht,lgt,rt)[0].cpu().numpy()};initmax=max(initmax,float(np.max(abs(pred['native']-pred['base']))))
    for kind in ['current','row','event']:
     mem,age,valid=gather(pcc[j],events,rows,kind);mem=torch.tensor(mem,device='cuda');age=torch.tensor(age,device='cuda');valid=torch.tensor(valid,device='cuda')
     result=[]
     for a in range(0,len(rows),4096):
      sl=slice(a,a+4096);result.append((sum(h(ht[sl],lgt[sl],rt[sl],mem[sl],age[sl],valid[sl])[0] for h in heads[kind])/len(heads[kind])).cpu().numpy())
     raw=np.concatenate(result);alpha=sel['selections'][kind]['alpha'];pred[kind]=(1-alpha)*pred['base']+alpha*raw
    for k,n in enumerate(names):stats[k,b+j]=moment(yy,pred[n])
    for n in store:store[n].append(pred[n])
    seq_store.append(np.full(len(rows),seq,np.int32));row_store.append(rows.astype(np.int16))
   if b%128==0:print('EVAL',b,len(ids),'sec',round(time.time()-start,1),flush=True)
 result={'selection':sel['selections'],'scores':{},'differences':{},'scored_rows':scorecount,'sequences':len(ids),'seconds':time.time()-start,'gpu_peak_bytes':torch.cuda.max_memory_allocated(),'causal_regime_mismatches':int(np.sum(reg!=true_reg)),'native_vs_halfcache_max_abs':initmax,'sha256':lock['sha256'],'note':'Frozen V1 selection. V2 historically inspected by project; paired-sequence CI conditional on choices, not multiplicity corrected.'}
 for k,n in enumerate(names):result['scores'][n]={'global':ms(stats[k].sum(0)),'by_regime':{str(r):ms(stats[k,true_reg==r].sum(0)) for r in range(4)}}
 rng=np.random.RandomState(75103)
 for ai,bi in [(2,1),(3,1),(4,1),(4,2),(4,3)]:
  dd=[]
  for _ in range(3000):
   ii=rng.randint(len(ids),size=len(ids));dd.append(ms(stats[ai,ii].sum(0))-ms(stats[bi,ii].sum(0)))
  result['differences'][f'{names[ai]}_minus_{names[bi]}']={'delta':ms(stats[ai].sum(0))-ms(stats[bi].sum(0)),'ci95':np.quantile(dd,[.025,.975]).tolist()}
 np.savez(OUT/'full_v2_moments.npz',moments=stats,names=names,seq=ids,regime=true_reg,route=reg)
 np.savez(OUT/'full_v2_predictions.npz',**{n:np.concatenate(a) for n,a in store.items()},seq=np.concatenate(seq_store),row_index=np.concatenate(row_store))
 (OUT/'full_v2_results.json').write_text(json.dumps(result,indent=2)+'\n');print('DONE',json.dumps(result),flush=True)
if __name__=='__main__':main()
