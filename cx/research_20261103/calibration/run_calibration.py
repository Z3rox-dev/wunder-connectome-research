"""Causal calibration screen: fit/select only V1, then evaluate fixed choice on V2.
Uses existing train-only LE8T caches; V2 excludes parameter training, but this
project has repeatedly used V2 for research, so it is NOT a fresh final holdout.
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_calibration.py
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np, json, time, argparse
from pathlib import Path
from scipy.signal import lfilter
ROOT=Path('/workspace/cx'); OUT=Path(__file__).parent
N=1873; L=20000; WARM=99
FEATURES=['warm_log_i0_price_delta','warm_log_i1_price_delta','warm_i0_quote_event_rate','warm_i0_volume_change','log_i0_delta_ema256','log_i1_delta_ema256','i0_quote_event_ema256','i0_quote_event_ema2048']
def splits():
 r=np.random.RandomState(0);r.permutation(10607);vp=r.permutation(N)
 return np.sort(vp[:936]),np.sort(vp[936:])
def stats(y,p,seq):
 out=np.zeros((N,2,6),np.float64)
 for t in range(2):
  yy=np.clip(y[:,t].astype(np.float64),-2,2);pp=np.clip(p[:,t].astype(np.float64),-2,2);w=np.abs(yy)
  for k,v in enumerate([w,w*yy,w*pp,w*yy*yy,w*pp*pp,w*yy*pp]):out[:,t,k]=np.bincount(seq,weights=v,minlength=N)
 return out

def score_stats(st):
 s,sy,sp,syy,spp,syp=np.moveaxis(np.asarray(st),-1,0)
 cov=syp-sy*sp/np.maximum(s,1e-30)
 den=np.sqrt(np.maximum(syy-sy*sy/np.maximum(s,1e-30),0)*np.maximum(spp-sp*sp/np.maximum(s,1e-30),0))
 return cov/np.maximum(den,1e-30)

def score(y,p,seq,ids):return score_stats(stats(y,p,seq)[ids].sum(0))
def fit(y,p,F,reg,seq,ids,kind,lam=0):
 use=np.isin(seq,ids);par=[]
 for g in range(4):
  useg=use&(reg[seq]==g); fg=F[useg].astype(np.float64)
  mu=fg.mean(0);sd=fg.std(0)+1e-6
  if kind=='warm':cols=np.arange(4)
  elif kind=='activity':cols=np.arange(4,8)
  elif kind=='all':cols=np.arange(8)
  else:cols=np.zeros(0,dtype=int)
  z=np.clip((fg[:,cols]-mu[cols])/sd[cols],-5,5); pp=p[useg].astype(np.float64); yy=np.clip(y[useg].astype(np.float64),-2,2)
  bs=[]
  for t in range(2):
   if kind=='scale':a=pp[:,t,None]
   else:a=np.column_stack([pp[:,t],np.ones(len(pp)),pp[:,t,None]*z])
   w=np.abs(yy[:,t]);sw=w.sum();aw=a*w[:,None]
   gram=aw.T@a/sw;rhs=aw.T@yy[:,t]/sw
   prior=np.zeros(a.shape[1]);prior[0]=1
   ridge=np.eye(a.shape[1])*lam
   # Strongly regularize global affine terms only mildly compared with extra activity terms.
   if len(prior)>1:ridge[:2,:2]*=0.1
   beta=np.linalg.solve(gram+ridge+np.eye(len(prior))*1e-10,rhs+ridge@prior)
   bs.append(beta)
  par.append({'mu':mu.tolist(),'sd':sd.tolist(),'cols':cols.tolist(),'beta':np.array(bs).tolist()})
 return par

def apply(p,F,reg,seq,par,kind):
 if kind=='identity':return p.copy()
 q=np.empty_like(p)
 for g in range(4):
  sl=reg[seq]==g;pp=p[sl];d=par[g];cols=d['cols'];z=np.clip((F[sl][:,cols]-np.array(d['mu'])[cols])/np.array(d['sd'])[cols],-5,5)
  for t in range(2):
   a=pp[:,t,None] if kind=='scale' else np.column_stack([pp[:,t],np.ones(len(pp)),pp[:,t,None]*z])
   q[sl,t]=a@np.array(d['beta'])[t]
 return q

def main():
 global OUT
 parser=argparse.ArgumentParser();parser.add_argument('--ensemble',choices=['label','student'],default='label');args=parser.parse_args()
 if args.ensemble=='student':OUT=OUT/'student';OUT.mkdir(exist_ok=True)
 names=[f'LE8T_s{s}' for s in [300,400,500,600]] if args.ensemble=='label' else ['STETT_s96','STETT_s197']
 start=time.time();vm=np.load(ROOT/'data/valid_m.npy',mmap_mode='r');mask=np.array(vm);mask[:,:WARM]=False
 seq,row=np.nonzero(mask);del mask
 yall=np.load(ROOT/'data/valid_y.npy',mmap_mode='r');y=np.array(yall[seq,row]);p=np.zeros_like(y)
 for name in names:
  with np.load(f'/dev/shm/q_{name}.npz') as z:
   full=z['v'];p+=full[seq,row].astype(np.float32)/len(names);del full
 print('loaded',len(seq),'scored rows',flush=True)
 x=np.load(ROOT/'data/valid_x.npy',mmap_mode='r');F=np.empty((len(seq),8),np.float32);reg=np.zeros(N,np.int64)
 clf=np.load(ROOT/'runs/regime_clf.npz');offsets=np.r_[0,np.cumsum(np.bincount(seq,minlength=N))]
 for i in range(N):
  xx=np.asarray(x[i],np.float32);d0=np.mean(np.abs(np.diff(xx[:,:22],axis=0)),1);d1=np.mean(np.abs(np.diff(xx[:,52:74],axis=0)),1)
  d0=np.r_[0,d0];d1=np.r_[0,d1];events=(xx[:,110]<-5).astype(np.float64)
  warm=xx[:99];dw=np.abs(np.diff(warm,axis=0));fc=np.r_[warm.mean(0),warm.std(0),dw.mean(0),(dw>1e-6).mean(0)]
  reg[i]=np.argmax(((fc-clf['mu'])/clf['sd'])@clf['coef'].T+clf['b'])
  w=np.array([np.log1p(d0[1:99].mean()),np.log1p(d1[1:99].mean()),events[:99].mean(),(dw[:,22:44]>1e-6).mean()])
  causal=[np.log1p(lfilter([1/256],[1,-255/256],d0)),np.log1p(lfilter([1/256],[1,-255/256],d1)),lfilter([1/256],[1,-255/256],events),lfilter([1/2048],[1,-2047/2048],events)]
  sl=slice(offsets[i],offsets[i+1]);r=row[sl];F[sl,:4]=w;F[sl,4:]=np.column_stack(causal)[r]
  if i%300==0:print('causal features',i,flush=True)
 v1,v2=splits();rng=np.random.RandomState(731);perm=rng.permutation(v1);a,b=np.sort(perm[:624]),np.sort(perm[624:])
 configs=[('identity',0),('scale',0),('affine',0)]+[(k,l) for k in ['warm','activity','all'] for l in [0.01,0.1,1.0]]
 val=[]
 for kind,lam in configs:
  pars=None if kind=='identity' else fit(y,p,F,reg,seq,a,kind,lam)
  q=apply(p,F,reg,seq,pars,kind);sc=score(y,q,seq,b);val.append({'kind':kind,'lambda':lam,'inner_score':sc.tolist(),'mean':float(sc.mean())});print('inner',kind,lam,sc,float(sc.mean()),flush=True)
 choice=max(val,key=lambda z:z['mean']);kind=choice['kind'];lam=choice['lambda'];pars=None if kind=='identity' else fit(y,p,F,reg,seq,v1,kind,lam);q=apply(p,F,reg,seq,pars,kind)
 base=stats(y,p,seq);new=stats(y,q,seq);bs=score_stats(base[v2].sum(0));ns=score_stats(new[v2].sum(0));diff=float((ns-bs).mean())
 # Sequence-block paired bootstrap: all rows within a sequence remain together.
 boot=[];rg=np.random.RandomState(912)
 for _ in range(2000):
  ids=rg.choice(v2,len(v2),replace=True);boot.append(float((score_stats(new[ids].sum(0))-score_stats(base[ids].sum(0))).mean()))
 truth=np.argmin(np.abs(np.load(ROOT/'data/valid_unit.npy')[:,None]-np.array([.125,.241,.469,.657])[None]),axis=1)
 report={'baseline':'mean of cached '+','.join(names)+' validation predictions','metric':'global masked WP, y/p clipped +/-2, weight abs(clipped y), then average targets','split':'common.splits RandomState(0), consume train permutation10607 then valid1873: V1=936 random sequences; V2=937 random sequences','v2_caveat':'No calibration fitting/selection on V2; baseline historical hyperparameter research repeatedly inspected V2. Not a pristine final or chronological holdout. Baseline checkpoint selected by V1; LE8T original training logs unavailable. Existing queue/job source documents LE8T train-only label models, KD=0; job_ett.sh documents STETT trained only on train with KD from ETT train-only teacher ensemble. train_pm mask model is trained on V1.','features':FEATURES,'feature_causality':'regime and warm features use only x[0:99]; running EMA at step t uses x[:t+1]; zero state per sequence; no labels or masks in feature construction','v1_inner_train_n':len(a),'v1_inner_selection_n':len(b),'inner_candidates':val,'selected':choice,'v2_baseline':bs.tolist(),'v2_selected':ns.tolist(),'v2_delta':diff,'paired_sequence_bootstrap_2000_delta_ci95':np.quantile(boot,[.025,.975]).tolist(),'regime_classifier_accuracy':float(np.mean(reg==truth)),'selected_parameters':pars,'elapsed_seconds':time.time()-start}
 report['v2_by_regime']={str(g):{'baseline':score_stats(base[v2[reg[v2]==g]].sum(0)).tolist(),'selected':score_stats(new[v2[reg[v2]==g]].sum(0)).tolist()} for g in range(4)}
 # Affine reference is a pre-specified diagnostic, never used to override the locked choice.
 pa=fit(y,p,F,reg,seq,v1,'affine',0);qa=apply(p,F,reg,seq,pa,'affine');sa=stats(y,qa,seq);av=score_stats(sa[v2].sum(0));bda=[]
 for _ in range(2000):
  ids=rg.choice(v2,len(v2),replace=True);bda.append(float((score_stats(sa[ids].sum(0))-score_stats(base[ids].sum(0))).mean()))
 extra=[]
 for _ in range(2000):
  ids=rg.choice(v2,len(v2),replace=True);extra.append(float((score_stats(new[ids].sum(0))-score_stats(sa[ids].sum(0))).mean()))
 report['selected_vs_affine']={'v2_delta':float((ns-av).mean()),'bootstrap_ci95':np.quantile(extra,[.025,.975]).tolist()}
 report['affine_reference']={'v2':av.tolist(),'v2_delta':float((av-bs).mean()),'bootstrap_ci95':np.quantile(bda,[.025,.975]).tolist(),'parameters':pa}
 np.savez(OUT/'sequence_moments.npz',base=base,selected=new,affine=sa)
 np.savez(OUT/'split_and_bootstrap.npz',v1=v1,v2=v2,inner_train=a,inner_select=b,selected_delta_bootstrap=boot,affine_delta_bootstrap=bda)
 report['bootstrap_caveat']='Intervals conditional on frozen V1 selection; no training/selection variability, multiple-testing correction, or protection against historical V2 reuse. Student is a follow-up transfer check.'
 report['elapsed_seconds']=time.time()-start
 config={'status':'research_only_not_production','fit_sequences':'V1 only (936 IDs in split_and_bootstrap.npz)','selection':'624 inner-train,312 inner-validation V1 sequences; choice frozen before V2','kind':choice['kind'],'ridge_lambda':choice['lambda'],'parameters':pars,'feature_names':FEATURES,'baseline':report['baseline'],'metric':report['metric']}
 (OUT/'parameters_v1.json').write_text(json.dumps(config,indent=2))
 (OUT/'results.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['inner_candidates','selected_parameters','affine_reference']},indent=2),flush=True)
if __name__=='__main__':main()
