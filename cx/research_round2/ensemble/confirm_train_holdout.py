"""Fixed V1-fitted readout confirmation on the400 training holdout sequences.
No fitting, hyperparameter selection or target-wise changes occur here.
Uniform post-warmup and train_pm weighted scores are diagnostics, NOT the official
masked challenge score because ground-truth train scoring masks are unavailable.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from run_conditional_ensemble import FAMILIES,static_apply,dynamic_apply,score_stats
ROOT=Path('/workspace/cx');OUT=Path(__file__).parent

def moments(y,p,extra):
 y=np.clip(np.asarray(y,np.float64),-2,2);p=np.clip(np.asarray(p,np.float64),-2,2);out=np.empty((2,6))
 for t in range(2):
  yy=y[:,t];pp=p[:,t];w=np.abs(yy)*extra
  out[t]=[w.sum(),(w*yy).sum(),(w*pp).sum(),(w*yy*yy).sum(),(w*pp*pp).sum(),(w*yy*pp).sum()]
 return out

def main():
 start=time.time();path=OUT/'readout_v1.json';config=json.loads(path.read_text());digest=hashlib.sha256(path.read_bytes()).hexdigest();rng=np.random.RandomState(0);hold=np.sort(rng.permutation(10607)[:400]);P=np.zeros((400,20000,3,2),np.float32)
 for j,(family,names) in enumerate(FAMILIES.items()):
  for name in names:
   with np.load(f'/dev/shm/q_{name}.npz') as z:
    assert z['h'].shape==(400,20000,2);P[:,:,j]+=z['h'].astype('f')/len(names)
  print('loaded',family,flush=True)
 X=np.load(ROOT/'data/train_x.npy',mmap_mode='r');Y=np.load(ROOT/'data/train_y.npy',mmap_mode='r');PM=np.load(ROOT/'data/train_pm.npy',mmap_mode='r');clf=np.load(ROOT/'runs/regime_clf.npz');reg=np.zeros(400,int)
 mom={key:np.empty((400,2,6)) for key in ['uniform_static','uniform_conditional','pseudo_static','pseudo_conditional']}
 for ii,s in enumerate(hold):
  warm=np.asarray(X[s,:99],np.float32);dw=np.abs(np.diff(warm,axis=0));f=np.r_[warm.mean(0),warm.std(0),dw.mean(0),(dw>1e-6).mean(0)];reg[ii]=np.argmax(((f-clf['mu'])/clf['sd'])@clf['coef'].T+clf['b'])
  event=(np.asarray(X[s,:,110])<-5).astype(float);ts=np.arange(20000);age=ts-np.maximum.accumulate(np.where(event,ts,0));ctx=np.column_stack([np.log1p(age),lfilter([1/256],[1,-255/256],event),lfilter([1/2048],[1,-2047/2048],event)]).astype('f');p=P[ii];seq=np.zeros(20000,int);rs=np.array([reg[ii]])
  b=static_apply(p,rs,seq,config['static']);q=dynamic_apply(p,b,ctx,rs,seq,config['conditional']);y=np.asarray(Y[s,99:],np.float32);w=np.asarray(PM[s,99:],np.float64)
  for typ,extra in [('uniform',np.ones(19901)),('pseudo',w)]:
   mom[typ+'_static'][ii]=moments(y,b[99:],extra);mom[typ+'_conditional'][ii]=moments(y,q[99:],extra)
  if ii%100==0:print('evaluated',ii,flush=True)
 result={'fixed_readout_sha256':digest,'fit':'unchanged V1-only weights','holdout_ids':hold.tolist(),'n_sequences':400,'n_rows':400*19901,'provenance':'train.py defaults fit=common.splits.fit and recipes use no subset override. Available original LE8LRUT_s96 and LE8TCNT_s96 logs show subset empty,kd0,vrep0. Remote original logs missing for remaining models; exclusion supported by source recipes and previous records, not immutable manifests. h cache ordering is sorted common.splits.hold in eval_mix.py.','mask_caveat':'No true train is_scored mask exists: uniform and train_pm-weighted metrics are diagnostics, not official challenge scores.','prior_use_caveat':'Hold400 was not used for current readout training/selection, but project history inspected it for prior research; not an untouched final test.','results':{}}
 for typ in ['uniform','pseudo']:
  a=mom[typ+'_static'];b=mom[typ+'_conditional'];base=score_stats(a.sum(0));new=score_stats(b.sum(0));rg=np.random.RandomState(9473);boot=[]
  for _ in range(3000):
   ids=rg.choice(400,400,replace=True);boot.append(float((score_stats(b[ids].sum(0))-score_stats(a[ids].sum(0))).mean()))
  result['results'][typ]={'static':base.tolist(),'conditional':new.tolist(),'delta':float((new-base).mean()),'paired_sequence_bootstrap_ci95':np.quantile(boot,[.025,.975]).tolist(),'by_regime':{str(g):{'static':score_stats(a[reg==g].sum(0)).tolist(),'conditional':score_stats(b[reg==g].sum(0)).tolist()} for g in range(4)}}
 result['seconds']=time.time()-start;(OUT/'train_holdout_results.json').write_text(json.dumps(result,indent=2));np.savez(OUT/'train_holdout_moments.npz',**mom,holdout=hold,regime=reg);print(json.dumps({k:v for k,v in result.items() if k!='holdout_ids'},indent=2),flush=True)
 assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
if __name__=='__main__':main()
