"""Explicit exploratory follow-up after seeing first V2 results.
Freeze scale=1,bias=0; select shape regularization ONLY on inner V1.
Do not evaluate V2 at all unless inner V1 selects challenger over baseline.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT']:os.environ[k]='1'
import sys,json,math,time,hashlib
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from optimize import Decoder,normalize,loss_corr,predict,metric,stats,bootstrap
STEPS=300;BATCH=8192

def fit(kind,lam,p,r,s,y,imp,ids):
 z=np.load(HERE/'base_tables.npz');model=Decoder(z['m1'],z['m0'],kind)
 model.gain.requires_grad_(False);model.bias.requires_grad_(False)
 opt=torch.optim.Adam([q for q in model.parameters() if q.requires_grad],lr=.035);rng=np.random.RandomState(73023)
 pp=torch.from_numpy(normalize(p[ids]));rr=torch.tensor(r[ids],dtype=torch.long);ss=torch.tensor(s[ids],dtype=torch.long);yy=torch.from_numpy(np.clip(y[ids],-2,2));ww=torch.from_numpy(imp[ids])
 for step in range(STEPS):
  rows=torch.from_numpy(rng.randint(len(ids),size=BATCH));pred=model(pp[rows],rr[rows],ss[rows]);loss=loss_corr(pred,yy[rows],ww[rows])+lam*model.penalty()
  opt.zero_grad();loss.backward();opt.step()
  for g in opt.param_groups:g['lr']=.003+.032*.5*(1+math.cos(math.pi*(step+1)/STEPS))
 assert model.gain.abs().max()==0 and model.bias.abs().max()==0
 return model

def main():
 start=time.time();pre=json.loads((HERE/'precommit.json').read_text());z=np.load(HERE/'base_tables.npz');p=np.load(HERE/'v1_p.npy',mmap_mode='r');d=np.load(HERE/'v1_metadata.npz');y=d['y'];r=d['r'];s=d['spread'];seq=d['seq']
 manifest=dict(status='EXPLORATORY FOLLOW-UP: first V2 results already seen',hypothesis='freeze affine, learn symmetric shape only',grid=[['regime',.01],['regime',.1],['spread',.01],['spread',.1]],
 selection='same inner V1 only, keep baseline if no improvement',steps=STEPS,batch=BATCH,replication='same chosen kind/lambda on seed300 without retuning if selected by innerV1 and positive V2')
 (HERE/'frozen_precommit.json').write_text(json.dumps(manifest,indent=2)+'\n')
 vm=np.load('/workspace/cx/data/valid_m.npy',mmap_mode='r');counts=np.bincount(seq,minlength=len(vm));imp=np.array([vm[q,99:].sum()/max(counts[q],1) for q in range(len(vm))],np.float32)[seq]
 tr=np.flatnonzero(np.isin(seq,pre['inner_fit']));va=np.flatnonzero(np.isin(seq,pre['inner_select']));base=Decoder(z['m1'],z['m0']);sc0=metric(y[va],predict(base,p[va],r[va],s[va]),imp[va]);rows=[]
 for kind,lam in manifest['grid']:
  model=fit(kind,lam,p,r,s,y,imp,tr);sc=metric(y[va],predict(model,p[va],r[va],s[va]),imp[va]);row=dict(kind=kind,lambda_=lam,score=sc,delta=sc['mean']-sc0['mean']);rows.append(row);print('inner',row,flush=True)
 best=max(rows,key=lambda z:z['score']['mean']);result=dict(exploratory=True,baseline_inner=sc0,candidates=rows,best=best,selected=best['delta']>0)
 (HERE/'frozen_selection.json').write_text(json.dumps(result,indent=2)+'\n')
 if not result['selected']:
  print('BASELINE RETAINED: no V2 reevaluation or second seed',flush=True);return
 model=fit(best['kind'],best['lambda_'],p,r,s,y,imp,np.arange(len(p)));torch.save(dict(kind=model.kind,state=model.state_dict(),selection=best),HERE/'frozen_decoder.pt')
 p2=np.load(HERE/'v2_p.npy',mmap_mode='r');d2=np.load(HERE/'v2_metadata.npz');yp=d2['y'];pr=predict(model,p2,d2['r'],d2['spread']);np.save(HERE/'v2_frozen_pred.npy',pr)
 st=stats(yp,pr,d2['seq'],d2['sequence_ids']);base_st=np.load(HERE/'v2_sequence_moments.npz')['base'];res=dict(score=metric(yp,pr),by_regime={str(k):metric(yp[d2['r']==k],pr[d2['r']==k]) for k in range(4)},delta_bootstrap=bootstrap(st,base_st))
 result.update(v2=res,seconds=time.time()-start,warning='V2 already observed; development result, not pristine holdout claim',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (HERE/'frozen_results.json').write_text(json.dumps(result,indent=2)+'\n');print('V2',json.dumps(res),flush=True)
if __name__=='__main__':main()
