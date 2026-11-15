import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT']:os.environ[k]='1'
import numpy as np,sys,json
sys.path.insert(0,'/workspace/cx');from common import wcorr_np
D='/workspace/cx/handoff/nov09_eval/';z=np.load(D+'selection_features.npz');q=np.load(D+'selection_predictions.npz');S=q['S'];R=q['R'];M=q['M'].astype(bool);te=np.isin(z['S'],z['te']);Y=z['Y'][te].astype(np.float64).clip(-2,2);X=z['F'][te];names=z['names'];assert np.array_equal(S,z['S'][te]);ids=z['te'];ii=np.arange(99,20000,16)
ens=np.load('/tmp/claude-0/-workspace/2873ed23-ad53-4fc5-ba56-4bb5d0505cc6/scratchpad/fresh/ens8_valid.npy',mmap_mode='r');P=np.concatenate([np.asarray(ens[s,ii],np.float64) for s in ids]);assert len(P)==len(S)
extra=[int(np.flatnonzero(names==n)[0]) for n in ['logit_pm','a0','a1','a2','a3','a4','a5','a6','a7','past_event_109','past_event_110']];XX=X[:,extra].astype(np.float64);XX=(XX-XX.mean(0))/XX.std(0).clip(1e-4);XX=XX.clip(-5,5)
weights={tag:q[tag].astype(float)+.1 for tag in ['causal_mask','C','CY','CF','CYF']};weights['true']=M.astype(float)+.1
rng=np.random.default_rng(901109);perm=rng.permutation(ids);foldmap={int(s):int(j%5) for j,s in enumerate(perm)};fold=np.array([foldmap[int(s)] for s in S])
def fmat(p,k,rich):
 a=p[:,k];c=p[:,1-k]
 F=np.c_[np.ones(len(p)),a,c]
 if rich>=1:F=np.c_[F,a*c,a*a,c*c,a*abs(a),c*abs(c),*[np.maximum(a-v,0) for v in [-1,-.5,0,.5,1]]]
 if rich>=2:F=np.c_[F,XX,XX*a[:,None]]
 return F

def metric(p,sel=None):
 if sel is None:sel=M
 return float(np.mean([wcorr_np(Y[sel,k],p[sel,k]) for k in range(2)]))
results={'base_score':metric(P),'base_regime':[metric(P,M&(R==r)) for r in range(4)],'nseq':len(ids),'nrows':len(S),'scored_rows':int(M.sum()),'fixed_folds':5,'seed':901109}
print(json.dumps(results),flush=True)
for rich,rg in [(0,.001),(1,.001),(2,.01)]:
 pred={n:P.copy() for n in weights};K=fmat(P,0,rich).shape[1]
 for r in range(4):
  rr=R==r
  for k in range(2):
   F=fmat(P,k,rich)
   for n,w0 in weights.items():
    for f in range(5):
     tr=rr&(fold!=f);te=rr&(fold==f);ff=F[tr];w=abs(Y[tr,k])*w0[tr];G=ff.T@(ff*w[:,None]);b=ff.T@(w*Y[tr,k]);prior=np.zeros(K);prior[1]=1
     pen=np.ones(K)*rg*G[0,0];pen[:3]*=.01;G.flat[::K+1]+=pen;b+=pen*prior;cf=np.linalg.solve(G,b);pred[n][te,k]=F[te]@cf
 report={n:{'score':metric(p),'regime':[metric(p,M&(R==r)) for r in range(4)]} for n,p in pred.items()}
 report['scored_delta_vs_causal']={n:report[n]['score']-report['causal_mask']['score'] for n in pred}
 # paired bootstrap over the 200 whole sequences preserves temporal dependence.
 predcols={n:np.stack([p[:,k] for k in range(2)],axis=1) for n,p in pred.items()}
 def sums(p):
  o=[]
  for s in ids:
   mm=(S==s)&M; yy=Y[mm];pp=p[mm].clip(-2,2);ww=abs(yy)
   o.append(np.stack([ww.sum(0),(ww*yy).sum(0),(ww*pp).sum(0),(ww*yy*yy).sum(0),(ww*pp*pp).sum(0),(ww*yy*pp).sum(0)],axis=0))
  return np.array(o)
 def scsum(a):
  W,sy,sp,syy,spp,syp=np.moveaxis(a,-2,0)
  return np.mean((syp-sy*sp/W)/np.sqrt((syy-sy*sy/W)*(spp-sp*sp/W)),axis=-1)
 sm={n:sums(p) for n,p in pred.items()};draw=np.random.default_rng(901109).integers(0,len(ids),(500,len(ids)));bsc={n:scsum(a[draw].sum(axis=1)) for n,a in sm.items()}
 report['bootstrap_vs_causal']={n:np.quantile(bs-bsc['causal_mask'],[.025,.5,.975]).tolist() for n,bs in bsc.items()}
 results[f'dim{K}_ridge{rg}']=report;print(K,json.dumps(report),flush=True)
json.dump(results,open('/workspace/cx/handoff/nov09_data/selection_moments.json','w'),indent=2)
