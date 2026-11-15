"""One fixed full-V2 evaluation after V1 selection; streaming, no probability cache."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT']:os.environ[k]='1'
os.environ['CX_FASTSCAN']='1'
import sys,json,time
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,'/workspace/cx');sys.path.insert(0,str(HERE))
from train import Head,moments,moment_score,EPS
from common import Net
ROOT=Path('/workspace/cx');CACHE=ROOT/'research_round2/joint_head'
def regime(x,c):
 x=x[:99].astype(np.float64);d=np.abs(np.diff(x,axis=0));f=np.r_[x.mean(0),x.std(0),d.mean(0),(d>1e-6).mean(0)]
 return int(np.argmax((f-c['mu'])/c['sd']@c['coef'].T+c['b']))
def main():
 torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.08);ar=torch.load(HERE/'selected.pt',map_location='cpu',weights_only=False);selection=ar['selection'];ss=selection['selections']
 if ss['tilted']['alpha']==0 or ss['tilted']['score']<=selection['base_tune']:
  print('SKIPPED: V1 did not select tilted head');return
 meta=json.loads((CACHE/'cache_ready.json').read_text());ck=torch.load(meta['backbone'],map_location='cpu',weights_only=False);model=Net(ck['dscale'],**ck['cfg']).cuda().eval();model.load_state_dict(ck['sd'])
 tab=np.load(HERE/'tables.npz');mu=torch.tensor(tab['h_mu'],device='cuda');sd=torch.tensor(tab['h_sd'],device='cuda');heads={}
 for kind in ['ordinary','tilted']:
  heads[kind]=[]
  for state in ar['states'][kind]:
   m=Head(kind,tab['m1'],tab['m0']).cuda();m.load_state_dict(state);m.eval();heads[kind].append(m)
 basehead=Head('ordinary',tab['m1'],tab['m0']).cuda();ids=np.array(meta['v2']);X=np.load(ROOT/'data/valid_x.npy',mmap_mode='r');Y=np.load(ROOT/'data/valid_y.npy',mmap_mode='r');M=np.load(ROOT/'data/valid_m.npy',mmap_mode='r');units=np.load(ROOT/'data/valid_unit.npy')
 truthreg=np.argmin(abs(units[:,None]-np.array([.125,.241,.469,.657])),1);clf=np.load(ROOT/'runs/regime_clf.npz');route=np.array([regime(np.asarray(X[i,:99]),clf) for i in ids]);names=['native','base','ordinary','tilted'];st=np.zeros((4,len(ids),2,6),np.float64);start=time.time();initerr=0.
 with torch.inference_mode():
  for bi in range(0,len(ids),8):
   bid=ids[bi:bi+8];xx=np.asarray(X[bid],np.float32);yy=np.asarray(Y[bid]);mask=np.array(M[bid]);mask[:,:99]=False;state=None
   for t in range(0,20000,1000):
    with torch.autocast('cuda',dtype=torch.bfloat16):out,state=model(torch.from_numpy(xx[:,t:t+1000]).cuda(),state)
    native=out[...,:2].float();h=((model.last_o.float().half().float().reshape(-1,192)-mu)/sd).clamp(-8,8);lg=out[...,2:].float().half().float().reshape(-1,2,15);r=torch.tensor(route[bi:bi+len(bid)],device='cuda')[:,None].expand(-1,out.shape[1]).reshape(-1)
    pb=basehead(h,lg,r)[0].reshape(native.shape);pred={'native':native,'base':pb}
    for kind in ['ordinary','tilted']:
     pr=sum(m(h,lg,r)[0] for m in heads[kind])/len(heads[kind]);alpha=ss[kind]['alpha'];pred[kind]=(1-alpha)*pb+alpha*pr.reshape(native.shape)
    initerr=max(initerr,float((native-pb).abs().max()))
    for k,name in enumerate(names):st[k,bi:bi+len(bid)]+=moments(yy[:,t:t+1000],pred[name].cpu().numpy(),mask[:,t:t+1000])
   if bi%128==0:print('fullV2',bi,len(ids),'seconds',round(time.time()-start),flush=True)
 result=dict(selection=ss,scored_rows=int(M[ids,99:].sum()),sequences=len(ids),scores={},differences={},seconds=time.time()-start,gpu_peak_bytes=torch.cuda.max_memory_allocated(),causal_regime_mismatches=int((route!=truthreg[ids]).sum()),native_vs_halfcache_max_abs=initerr,
 note='No hyperparameters selected on V2; two-head-seed ensembles, frozen Train-only backbone. V2 historically explored elsewhere.')
 for k,name in enumerate(names):result['scores'][name]=dict(global_wp=moment_score(st[k].sum(0)),by_regime={str(r):moment_score(st[k,truthreg[ids]==r].sum(0)) for r in range(4)})
 rng=np.random.RandomState(75213)
 for a,b in [(2,1),(3,1),(3,2)]:
  dd=[]
  for _ in range(2000):
   ii=rng.randint(len(ids),size=len(ids));dd.append(moment_score(st[a,ii].sum(0))-moment_score(st[b,ii].sum(0)))
  result['differences'][f'{names[a]}_minus_{names[b]}']=dict(delta=moment_score(st[a].sum(0))-moment_score(st[b].sum(0)),ci95=np.quantile(dd,[.025,.975]).tolist(),fraction_positive=float((np.array(dd)>0).mean()))
 np.savez(HERE/'full_v2_moments.npz',moments=st,names=np.array(names),sequence=ids,regime=truthreg[ids],causal_route=route)
 (HERE/'full_v2_results.json').write_text(json.dumps(result,indent=2)+'\n');print('DONE',json.dumps(result),flush=True)
if __name__=='__main__':main()
