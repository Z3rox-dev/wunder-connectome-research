"""CPU diagnostic: are joint-target priors transportable after causal context matching?
No model training, no GPU, no V2. V1fit estimators -> disjoint V1select diagnostics.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT']:os.environ[k]='1'
from pathlib import Path
import sys,json,time
import numpy as np
ROOT=Path('/workspace/cx');HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from common import EDGES,splits
NC=64;NY=225;STRIDE=16

def aggregate(src,ids):
 X=np.load(ROOT/'data'/f'{src}_x.npy',mmap_mode='r');Y=np.load(ROOT/'data'/f'{src}_y.npy',mmap_mode='r');U=np.load(ROOT/'data'/f'{src}_unit.npy')
 Q=np.load(ROOT/'data'/('train_pm.npy' if src=='train' else 'valid_m.npy'),mmap_mode='r');SW=np.load(ROOT/'research_round2/decoder/spread_v1fit.npy')
 kinds=['all','selected','recipe'];count={k:np.zeros((len(ids),NC,NY),np.float32) for k in kinds};energy={k:np.zeros((len(ids),NC,NY),np.float32) for k in kinds};step=np.arange(99,20000,STRIDE)
 for j,i in enumerate(ids):
  r=int(np.argmin(abs(U[i]-np.array([.125,.241,.469,.657]))));x=np.asarray(X[i]);y=np.clip(np.asarray(Y[i,step],np.float64),-2,2)
  bins=np.searchsorted(EDGES,y,side='left');cls=bins[:,0]*15+bins[:,1]
  spr=np.clip(np.rint(np.asarray(x[step,:22],np.float64)@SW[r,:22]+SW[r,22]).astype(int)-1,0,3) if r in(0,2) else np.zeros(len(step),int)
  ev=np.where(x[:,110]<-5,np.arange(20000),0);age=np.arange(20000)-np.maximum.accumulate(ev);ab=np.searchsorted([1,10,100],age[step],side='right');ctx=r*16+spr*4+ab
  flat=ctx*NY+cls;q=np.asarray(Q[i,step],np.float64);en=np.abs(y).sum(1)/2
  for k,w in [('all',np.ones(len(step))),('selected',q),('recipe',.1+q)]:
   count[k][j]=np.bincount(flat,weights=w,minlength=NC*NY).reshape(NC,NY)
   energy[k][j]=np.bincount(flat,weights=w*en,minlength=NC*NY).reshape(NC,NY)
 return count,energy

def priors(count,coarse=False):
 if coarse:
  z=count.reshape(4,16,NY).sum(1);theta=(z+.25)/(z.sum(1,keepdims=True)+.25*NY);return np.repeat(theta,16,axis=0)
 # Dirichlet prior towards within-regime target frequencies.
 z=count.reshape(4,16,NY).sum(1);back=(z+.25)/(z.sum(1,keepdims=True)+.25*NY);back=np.repeat(back,16,axis=0)
 return (count+64*back)/(count.sum(1,keepdims=True)+64)

def summary(delta,weights):
 total=float(delta.sum()/weights.sum());rng=np.random.RandomState(75142);b=[]
 for _ in range(2000):
  ii=rng.randint(len(delta),size=len(delta));b.append(delta[ii].sum()/weights[ii].sum())
 return dict(nll_improvement_nats=total,ci95=np.quantile(b,[.025,.975]).tolist(),positive_fraction=float((np.array(b)>0).mean()))

def main():
 start=time.time();pre=json.loads((ROOT/'research_round2/decoder/precommit.json').read_text());sp=splits();u=np.load(ROOT/'data/train_unit.npy');reg=np.argmin(abs(u[:,None]-np.array([.125,.241,.469,.657])),1);rng=np.random.RandomState(75141)
 tr=np.sort(np.concatenate([rng.choice(sp['fit'][reg[sp['fit']]==r],64,False) for r in range(4)]));vfit=np.array(pre['inner_fit']);vsel=np.array(pre['inner_select'])
 ct,et=aggregate('train',tr);print('train done',flush=True);cf,ef=aggregate('valid',vfit);print('vfit done',flush=True);cv,ev=aggregate('valid',vsel);print('vselect done',flush=True)
 out=dict(protocol='Train256(64/regime),V1fit624,V1select312; every16th row>=99; zero V2; no GPU',classes='225 joint price-bin pairs using official-clipped y and common.EDGES',
 context='regime x spread(r0/r2) x causal rows since a6 event [0,1..9,10..99,100+]',tests={})
 for src in ['all','selected','recipe']:
  for coarse in [True,False]:
   a=ct[src].sum(0);b=cf[src].sum(0);ta=priors(a,coarse);tb=priors(b,coarse)
   ratio=np.clip(tb/ta,.5,2);adj=ta*ratio;adj/=adj.sum(1,keepdims=True)
   logdiff=np.log(adj/ta);n=cv[src];e=ev[src];key=f'{src}_'+('regime' if coarse else 'context')
   base=-(n*np.log(ta)).sum()/n.sum();new=-(n*np.log(adj)).sum()/n.sum()
   delta=(n*logdiff).sum((1,2));w=n.sum((1,2));edelta=(e*logdiff).sum((1,2));ew=e.sum((1,2))
   result=dict(base_nll=float(base),transported_nll=float(new),row=summary(delta,w),target_energy=summary(edelta,ew),
    per_regime={str(r):summary(delta_,weights_) for r in [] for delta_,weights_ in []})
   result['by_regime']={}
   for r in range(4):
    sl=slice(r*16,(r+1)*16);dr=(n[:,sl]*logdiff[sl]).sum((1,2));wr=n[:,sl].sum((1,2));use=wr>0;result['by_regime'][str(r)]=summary(dr[use],wr[use])
   out['tests'][key]=result;print(key,result,flush=True)
 out['seconds']=time.time()-start;out['caveat']='Coarse-context prior shift is not proof of pure label shift; omitted covariates and mask-model errors may explain it. NLL gains are not WP gains.'
 (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n');np.savez(HERE/'priors.npz',train=tr,v1fit=vfit,v1select=vsel,**{f'train_{k}':ct[k].sum(0) for k in ct},**{f'v1fit_{k}':cf[k].sum(0) for k in cf})
if __name__=='__main__':main()
