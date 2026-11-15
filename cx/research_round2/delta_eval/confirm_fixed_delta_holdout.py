"""Final fixed-alpha confirmation on train hold400; no fitting or selection."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','TORCH_NT']:os.environ[k]='1'
import sys,json,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).parent;WORK=HERE/'confirmation4096_s71103';ROOT=Path('/workspace/cx')
sys.path.insert(0,str(ROOT/'research_round2/ensemble'))
from confirm_train_holdout import moments
from run_conditional_ensemble import FAMILIES,static_apply,score_stats
from evaluate_delta_blends import sha,blend

def main():
 start=time.time();lockfile=WORK/'selection_lock.json';lockhash=sha(lockfile);lock=json.loads(lockfile.read_text());cp=Path(lock['checkpoint_sources']['delta']['frozen']);digest=sha(cp);assert digest==lock['checkpoint_sources']['delta']['sha256'];cfg=json.loads((WORK/'static_control_frozen.json').read_text());spec=lock['selection']['delta'];hold=np.sort(np.random.RandomState(0).permutation(10607)[:400]);fit=lock['checkpoint_sources']['delta']['manifest']['fit_indices'];assert not np.intersect1d(hold,fit).size
 P=np.zeros((400,20000,3,2),np.float32)
 for j,(family,names) in enumerate(FAMILIES.items()):
  for name in names:
   with np.load(f'/dev/shm/q_{name}.npz') as z:P[:,:,j]+=z['h'].astype('f')/len(names)
  print('loaded',family,flush=True)
 X=np.load(ROOT/'data/train_x.npy',mmap_mode='r');Y=np.load(ROOT/'data/train_y.npy',mmap_mode='r');PM=np.load(ROOT/'data/train_pm.npy',mmap_mode='r');clf=np.load(ROOT/'runs/regime_clf.npz');reg=np.empty(400,int)
 sys.path.insert(0,str(ROOT/'research_round2/delta'));from delta_model import build,torch
 torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(2.25*1024**3/torch.cuda.get_device_properties(0).total_memory);ck=torch.load(cp,map_location='cpu',weights_only=False);model=build(ck['kind'],ck['dscale'],ck['manifest']['config']['seed']);model.load_state_dict(ck['sd']);model.cuda().eval();del ck
 mom={k:np.empty((400,2,6)) for k in ['uniform_static','uniform_delta','pseudo_static','pseudo_delta']}
 with torch.no_grad():
  for a in range(0,400,4):
   ix=hold[a:a+4];xx=torch.from_numpy(np.asarray(X[ix],np.float32)).cuda();state=None;parts=[]
   for t in range(0,20000,1000):
    with torch.autocast('cuda',dtype=torch.bfloat16):o,state=model(xx[:,t:t+1000],state)
    parts.append(o[...,:2].float().cpu().numpy())
   pred=np.concatenate(parts,1)
   for j,s in enumerate(ix):
    i=a+j;w=np.asarray(X[s,:99],np.float32);dw=np.abs(np.diff(w,axis=0));f=np.r_[w.mean(0),w.std(0),dw.mean(0),(dw>1e-6).mean(0)];reg[i]=np.argmax(((f-clf['mu'])/clf['sd'])@clf['coef'].T+clf['b']);seq=np.zeros(20000,int);r=np.array([reg[i]]);base=static_apply(P[i],r,seq,cfg['static']);q=blend(base,pred[j],r,seq,spec['alpha'],spec['route']);y=np.asarray(Y[s,99:],np.float32)
    for typ,extra in [('uniform',np.ones(19901)),('pseudo',np.asarray(PM[s,99:],np.float64))]:mom[typ+'_static'][i]=moments(y,base[99:],extra);mom[typ+'_delta'][i]=moments(y,q[99:],extra)
   if a%100==0:print('infer/scored',a,'seconds',round(time.time()-start,1),flush=True)
 old=np.load(ROOT/'research_round2/ensemble/train_holdout_moments.npz');errors={typ:float(np.max(np.abs(mom[typ+'_static']-old[typ+'_static']))) for typ in ['uniform','pseudo']};assert max(errors.values())<1e-6,errors
 result={'fixed_delta_checkpoint_sha256':digest,'fixed_selection_lock_sha256':lockhash,'selection':spec,'holdout_count':400,'postwarmup_rows':400*19901,'holdout_fit_intersection':0,'static_moments_max_error_vs_prior_check':errors,'metric_caveat':'Uniform and train_pm-weighted diagnostics, NOT official mask score; true train is_scored unavailable.','history_caveat':'No current fitting/selection used hold400, but project historically inspected this split.','results':{}}
 for typ in ['uniform','pseudo']:
  base=mom[typ+'_static'];new=mom[typ+'_delta'];bs=score_stats(base.sum(0));ns=score_stats(new.sum(0));rng=np.random.RandomState(81271);boot=[]
  for _ in range(3000):
   ids=rng.choice(400,400,replace=True);boot.append(float((score_stats(new[ids].sum(0))-score_stats(base[ids].sum(0))).mean()))
  result['results'][typ]={'static':bs.tolist(),'delta_blend':ns.tolist(),'delta':float((ns-bs).mean()),'paired_sequence_ci95':np.quantile(boot,[.025,.975]).tolist(),'by_regime':{str(g):{'static':score_stats(base[reg==g].sum(0)).tolist(),'delta_blend':score_stats(new[reg==g].sum(0)).tolist()} for g in range(4)}}
 result['runtime_seconds']=time.time()-start;result['peak_cuda_allocated_bytes']=int(torch.cuda.max_memory_allocated());assert sha(cp)==digest and sha(lockfile)==lockhash
 (WORK/'train_holdout_results.json').write_text(json.dumps(result,indent=2));np.savez(WORK/'train_holdout_moments.npz',**mom,holdout=hold,regime=reg);print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
