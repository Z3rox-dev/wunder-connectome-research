"""New family-conditional readout; fit/select only V1, final V2 evaluated once.
CPU-only. All source predictions are train-only families documented in project
scripts. Source checkpoints were selected on V1; historical V2 reuse is disclosed.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np,json,time,sys
from pathlib import Path
from scipy.signal import lfilter
ROOT=Path('/workspace/cx');OUT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'research_20261103/calibration'))
from run_calibration import splits,stats,score_stats
FAMILIES={'minGRU':[f'LE8T_s{s}' for s in [300,400,500,600,700,800,900,1000]],'LRU':[f'LE8LRUT_s{s}' for s in [96,197,300]],'TCN':['LE8TCNT_s96']}
CONF_NAMES=['abs_family_mean','family_std','relative_disagreement','fraction_disagreeing_sign','cross_target_mean_difference']
CTX_NAMES=['log_quote_age','quote_event_ema256','quote_event_ema2048']

def static_design(p,t,kind):
 if kind=='same_target':return np.column_stack([p[:,:,t],np.ones(len(p))]).astype(np.float64)
 return np.column_stack([p.reshape(len(p),6),np.ones(len(p))]).astype(np.float64)

def static_fit(y,p,reg,seq,ids,kind,lam):
 pars=[];fitids=np.isin(seq,ids)
 for g in range(4):
  use=fitids&(reg[seq]==g);pp=p[use];yy=np.clip(y[use],-2,2).astype(np.float64);betas=[]
  for t in range(2):
   a=static_design(pp,t,kind);w=np.abs(yy[:,t]);total=w.sum();G=(a*w[:,None]).T@a/total;b=(a*w[:,None]).T@yy[:,t]/total
   prior=np.zeros(a.shape[1]);prior[t if kind=='joint_targets' else 0]=1
   penalty=np.diag(np.maximum(np.diag(G),1e-5))*lam;penalty[-1,-1]=lam*.1
   betas.append(np.linalg.solve(G+penalty+np.eye(len(prior))*1e-10,b+penalty@prior).tolist())
  pars.append(betas)
 return {'kind':kind,'lambda':lam,'coefficients':pars}

def static_apply(p,reg,seq,config):
 kind=config['kind']
 if kind=='minGRU':return p[:,0].copy()
 if kind=='uniform_members':return np.einsum('nkt,k->nt',p,np.array([8,3,1])/12).astype('f')
 if kind=='uniform_families':return p.mean(1)
 out=np.empty((len(p),2),np.float32)
 for g in range(4):
  use=reg[seq]==g
  for t in range(2):out[use,t]=static_design(p[use],t,kind)@np.array(config['coefficients'][g][t])
 return out

def cond_features(p,ctx,t,kind):
 mean=p[:,:,t].mean(1);std=p[:,:,t].std(1)
 conf=np.column_stack([np.abs(mean),std,std/(.1+np.abs(mean)),np.mean(np.sign(p[:,:,t])!=np.sign(mean[:,None]),1),np.abs(p[:,:,0].mean(1)-p[:,:,1].mean(1))])
 if kind=='confidence':return conf
 if kind=='context':return ctx
 return np.column_stack([conf,ctx])

def dynamic_fit(y,p,base,ctx,reg,seq,ids,kind,lam):
 pars=[];fitids=np.isin(seq,ids)
 for g in range(4):
  use=fitids&(reg[seq]==g);pp=p[use];cc=ctx[use];yy=np.clip(y[use],-2,2).astype(np.float64);bb=base[use];targets=[]
  for t in range(2):
   f=cond_features(pp,cc,t,kind).astype(np.float64);mu=f.mean(0);sd=f.std(0)+1e-6;z=np.clip((f-mu)/sd,-5,5)
   dif=pp[:,1:,t]-pp[:,0:1,t];a=(dif[:,:,None]*z[:,None,:]).reshape(len(pp),-1)
   w=np.abs(yy[:,t]);total=w.sum();G=(a*w[:,None]).T@a/total;b=(a*w[:,None]).T@(yy[:,t]-bb[:,t])/total
   penalty=np.diag(np.maximum(np.diag(G),1e-5))*lam;beta=np.linalg.solve(G+penalty+np.eye(G.shape[0])*1e-10,b)
   targets.append({'mu':mu.tolist(),'sd':sd.tolist(),'beta':beta.tolist()})
  pars.append(targets)
 return {'kind':kind,'lambda':lam,'parameters':pars}

def dynamic_apply(p,base,ctx,reg,seq,config):
 if config['kind']=='identity':return base.copy()
 q=base.copy()
 for g in range(4):
  use=reg[seq]==g
  if not np.any(use):continue
  pp=p[use]
  for t in range(2):
   d=config['parameters'][g][t];f=cond_features(pp,ctx[use],t,config['kind']);z=np.clip((f-np.array(d['mu']))/np.array(d['sd']),-5,5)
   a=((pp[:,1:,t]-pp[:,0:1,t])[:,:,None]*z[:,None,:]).reshape(len(pp),-1)
   q[use,t]+=a@np.array(d['beta'])
 return q

def main():
 start=time.time();mask=np.array(np.load(ROOT/'data/valid_m.npy',mmap_mode='r'));mask[:,:99]=False;seq,row=np.nonzero(mask);del mask
 y=np.array(np.load(ROOT/'data/valid_y.npy',mmap_mode='r')[seq,row]);p=np.zeros((len(seq),3,2),np.float32)
 for j,(family,names) in enumerate(FAMILIES.items()):
  for name in names:
   with np.load(f'/dev/shm/q_{name}.npz') as z:
    full=z['v'];p[:,j]+=full[seq,row].astype('f')/len(names);del full
  print('loaded',family,flush=True)
 x=np.load(ROOT/'data/valid_x.npy',mmap_mode='r');ctx=np.empty((len(seq),3),np.float32);reg=np.empty(1873,int);clf=np.load(ROOT/'runs/regime_clf.npz');offsets=np.r_[0,np.cumsum(np.bincount(seq,minlength=1873))]
 for i in range(1873):
  # Full sequence event series used only with causal cumulative/filter operations.
  event=(np.asarray(x[i,:,110])<-5).astype(float);t=np.arange(20000);age=t-np.maximum.accumulate(np.where(event,t,0));sl=slice(offsets[i],offsets[i+1]);r=row[sl]
  ctx[sl]=np.column_stack([np.log1p(age),lfilter([1/256],[1,-255/256],event),lfilter([1/2048],[1,-2047/2048],event)])[r]
  w=np.asarray(x[i,:99],np.float32);dw=np.abs(np.diff(w,axis=0));f=np.r_[w.mean(0),w.std(0),dw.mean(0),(dw>1e-6).mean(0)];reg[i]=np.argmax(((f-clf['mu'])/clf['sd'])@clf['coef'].T+clf['b'])
 v1,v2=splits();perm=np.random.RandomState(19473).permutation(v1);tr=np.sort(perm[:624]);va=np.sort(perm[624:]);inside=[]
 stat_specs=[('minGRU',0),('uniform_members',0),('uniform_families',0)]+[(k,l) for k in ['same_target','joint_targets'] for l in [0.0001,.001,.01,.1]]
 for kind,lam in stat_specs:
  cfg={'kind':kind,'lambda':lam} if kind in ['minGRU','uniform_members','uniform_families'] else static_fit(y,p,reg,seq,tr,kind,lam)
  q=static_apply(p,reg,seq,cfg);s=score_stats(stats(y,q,seq)[va].sum(0));inside.append({'kind':kind,'lambda':lam,'score':s.tolist(),'mean':float(s.mean())});print('inner static',kind,lam,float(s.mean()),flush=True)
 best=max(inside,key=lambda d:d['mean']);cfg0={'kind':best['kind'],'lambda':best['lambda']} if best['kind'] in ['minGRU','uniform_members','uniform_families'] else static_fit(y,p,reg,seq,tr,best['kind'],best['lambda']);base=static_apply(p,reg,seq,cfg0)
 din=[{'kind':'identity','lambda':0,'score':best['score'],'mean':best['mean']}]
 for kind in ['confidence','context','both']:
  for lam in [.1,1,10,100]:
   cfg=dynamic_fit(y,p,base,ctx,reg,seq,tr,kind,lam);q=dynamic_apply(p,base,ctx,reg,seq,cfg);s=score_stats(stats(y,q,seq)[va].sum(0));din.append({'kind':kind,'lambda':lam,'score':s.tolist(),'mean':float(s.mean())});print('inner dynamic',kind,lam,float(s.mean()),flush=True)
 pick=max(din,key=lambda d:d['mean']);print('LOCKED',best,pick,flush=True)
 # Save the decisions before any V2 scoring and refit on V1 only.
 (OUT/'selection_lock.json').write_text(json.dumps({'static':best,'dynamic':pick,'selection_split':'RandomState19473 V1 only 624 fit+312 select','candidates_static':inside,'candidates_dynamic':din},indent=2))
 static_cfg={'kind':best['kind'],'lambda':best['lambda']} if best['kind'] in ['minGRU','uniform_members','uniform_families'] else static_fit(y,p,reg,seq,v1,best['kind'],best['lambda']);base=static_apply(p,reg,seq,static_cfg)
 dyn_cfg={'kind':'identity','lambda':0} if pick['kind']=='identity' else dynamic_fit(y,p,base,ctx,reg,seq,v1,pick['kind'],pick['lambda']);q=dynamic_apply(p,base,ctx,reg,seq,dyn_cfg)
 moments={name:stats(y,p[:,j],seq) for j,name in enumerate(FAMILIES)};moments['static']=stats(y,base,seq);moments['conditional']=stats(y,q,seq)
 scores={name:score_stats(s[v2].sum(0)).tolist() for name,s in moments.items()};rng=np.random.RandomState(7741);boots=[]
 for _ in range(3000):
  ids=rng.choice(v2,len(v2),replace=True);boots.append(float((score_stats(moments['conditional'][ids].sum(0))-score_stats(moments['static'][ids].sum(0))).mean()))
 report={'families':FAMILIES,'static_inner_candidates':inside,'dynamic_inner_candidates':din,'selected_static':best,'selected_dynamic':pick,'v2_scores':scores,'conditional_minus_static':float(np.mean(scores['conditional'])-np.mean(scores['static'])),'paired_sequence_bootstrap_ci95':np.quantile(boots,[.025,.975]).tolist(),'causal_confidence_features':CONF_NAMES,'causal_context_features':CTX_NAMES,'runtime_seconds':time.time()-start,'caveats':['V2 excludes new fitting and selection, but was historically reused in project research.','V1/V2 are randomized sequence splits, not chronological.','Cached checkpoints were selected on V1. Family provenance reconstructed from scripts, not immutable training manifests.','Sequence bootstrap conditional on frozen V1 selection; no historical multiple-testing correction.','Research readout only; no inference runtime or leaderboard claim.']}
 report['v2_by_regime']={str(g):{name:score_stats(s[v2[reg[v2]==g]].sum(0)).tolist() for name,s in moments.items()} for g in range(4)}
 config={'status':'research_only','fit':'V1 only','families':FAMILIES,'family_order':list(FAMILIES),'static':static_cfg,'conditional':dyn_cfg}
 (OUT/'readout_v1.json').write_text(json.dumps(config,indent=2));(OUT/'results.json').write_text(json.dumps(report,indent=2));np.savez(OUT/'sequence_moments.npz',**moments,v1=v1,v2=v2,inner_train=tr,inner_select=va,bootstrap_delta=boots)
 # Tiny deterministic replay fixture for implementation verification.
 take=np.arange(0,min(len(seq),10000),25);np.savez(OUT/'reference_fixture.npz',predictions=p[take],context=ctx[take],regime=reg[seq[take]],static=base[take],conditional=q[take])
 print('FINAL',json.dumps({k:v for k,v in report.items() if 'candidates' not in k and k!='v2_by_regime'},indent=2),flush=True)
if __name__=='__main__':main()
