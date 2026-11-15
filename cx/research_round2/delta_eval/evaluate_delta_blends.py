"""Two-phase blinded evaluation of custom GatedDeltaNet vs matched minGRU.
V1 phase: freeze completed checkpoints, infer ONLY V1, choose identical blend grids.
V2 phase: requires an existing selection lock, unchanged hashes, --allow-v2.
No additional fitting occurs in V2. Strong static control is the earlier V1-only
joint-target readout of train-only minGRU8/LRU3/TCN1 families.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT']:os.environ[k]='1'
import argparse,hashlib,json,shutil,sys,time
from pathlib import Path
import numpy as np
ROOT=Path('/workspace/cx');HERE=Path(__file__).parent;ENSEMBLE=ROOT/'research_round2/ensemble';DELTA=ROOT/'research_round2/delta'
sys.path.insert(0,str(ENSEMBLE))
from run_conditional_ensemble import FAMILIES,static_apply,splits,stats,score_stats
ALPHAS=[0.,.025,.05,.1,.2,.3,.5]
ROUTES=['global','r3_only']
KINDS=['delta','mingru','mingru256']

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  while b:=f.read(8*1024*1024):h.update(b)
 return h.hexdigest()

def matching_training_process(kind,nseq,seed):
 found=[]
 for path in Path('/proc').iterdir():
  if not path.name.isdigit() or int(path.name)==os.getpid():continue
  try:cmd=(path/'cmdline').read_bytes().decode(errors='replace').split('\0')
  except (FileNotFoundError,PermissionError,ProcessLookupError):continue
  if not any(x.endswith(('train_pilot.py','train_capacity.py')) for x in cmd):continue
  def arg(k):
   try:return cmd[cmd.index(k)+1]
   except (ValueError,IndexError):
    return next((v.split('=',1)[1] for v in cmd if v.startswith(k+'=')),None)
  run_kind=arg('--kind') or ('mingru256' if any(v.endswith('train_capacity.py') for v in cmd) else None)
  if run_kind==kind and arg('--nseq')==str(nseq) and arg('--seed')==str(seed):found.append(int(path.name))
 return found

def completed_pair(base,nseq,seed,epochs):
 protocol=json.loads((base/'confirmation_protocol.json').read_text())
 for asset,digest in protocol.get('shared_asset_sha256',{}).items():
  assert sha(asset)==digest,'shared model asset changed since predeclared protocol: '+asset
 for kind in KINDS:
  folder=base/f'{kind}_n{nseq}_s{seed}'
  hist=json.loads((folder/'history.json').read_text())
  manifest=json.loads((folder/'manifest.json').read_text())
  assert len(hist)==epochs and hist[-1]['epoch']==epochs,(kind,'not all epochs completed')
  assert manifest['config']['nseq']==nseq and manifest['config']['seed']==seed
  assert manifest['config']['epochs']==epochs
  source='capacity_model.py' if kind=='mingru256' else 'delta_model.py'
  assert manifest['source_sha256'][source]==sha(DELTA/source),'custom model source changed since training'
  assert not matching_training_process(kind,nseq,seed),(kind,'training process still running')
  assert (folder/'best.pt').is_file() and (folder/'last.pt').is_file()
 return True

def baseline(split):
 dest=HERE/f'baseline_{split}.npz';control=ENSEMBLE/'static_control_v1.json'
 if dest.exists():
  z=np.load(dest);assert str(z['control_sha256'])==sha(control);return z
 v1,v2=splits();ids=v1 if split=='v1' else v2
 vm=np.load(ROOT/'data/valid_m.npy',mmap_mode='r');yy=np.load(ROOT/'data/valid_y.npy',mmap_mode='r')
 ss=[];rr=[]
 for i in ids:
  m=np.array(vm[i]);m[:99]=False;r=np.flatnonzero(m);ss.append(np.full(len(r),i,np.int32));rr.append(r.astype(np.int16))
 seq=np.concatenate(ss);row=np.concatenate(rr);y=np.array(yy[seq,row],np.float32);p=np.zeros((len(seq),3,2),np.float32)
 for j,(family,names) in enumerate(FAMILIES.items()):
  for name in names:
   with np.load(f'/dev/shm/q_{name}.npz') as cache:
    full=cache['v'];p[:,j]+=full[seq,row].astype('f')/len(names);del full
  print('baseline',split,family,flush=True)
 x=np.load(ROOT/'data/valid_x.npy',mmap_mode='r');clf=np.load(ROOT/'runs/regime_clf.npz');reg=np.full(1873,-1,np.int8)
 for i in ids:
  w=np.asarray(x[i,:99],np.float32);dw=np.abs(np.diff(w,axis=0));f=np.r_[w.mean(0),w.std(0),dw.mean(0),(dw>1e-6).mean(0)];reg[i]=np.argmax(((f-clf['mu'])/clf['sd'])@clf['coef'].T+clf['b'])
 cfg=json.loads(control.read_text());base=static_apply(p,reg,seq,cfg['static'])
 np.savez(dest,ids=ids,seq=seq,row=row,y=y,base=base,reg=reg,control_sha256=sha(control))
 return np.load(dest)

def infer(checkpoint,data,outfile,bs):
 if outfile.exists():
  z=np.load(outfile);assert str(z['checkpoint_sha256'])==sha(checkpoint);return z['prediction']
 sys.path.insert(0,str(DELTA));from delta_model import build,torch
 torch.set_num_threads(1)
 total=torch.cuda.get_device_properties(0).total_memory
 torch.cuda.set_per_process_memory_fraction(min(.95,2.25*1024**3/total))
 ck=torch.load(checkpoint,map_location='cpu',weights_only=False);seed=ck['manifest']['config']['seed']
 if ck['kind']=='mingru256':
  from capacity_model import build as capacity_build
  model=capacity_build(ck['kind'],ck['dscale'],seed)
 else:model=build(ck['kind'],ck['dscale'],seed)
 model.load_state_dict(ck['sd']);model=model.cuda().eval()
 del ck
 x=np.load(ROOT/'data/valid_x.npy',mmap_mode='r');ids=data['ids'];seq=data['seq'];row=data['row'];pred=np.empty((len(seq),2),np.float32);counts=np.bincount(seq,minlength=1873);offset=np.r_[0,np.cumsum(counts)];start=time.time()
 with torch.no_grad():
  for a in range(0,len(ids),bs):
   ix=ids[a:a+bs];xx=torch.from_numpy(np.asarray(x[ix],np.float32)).cuda();state=None;parts=[]
   for t in range(0,20000,1000):
    with torch.autocast('cuda',dtype=torch.bfloat16):o,state=model(xx[:,t:t+1000],state)
    parts.append(o[...,:2].float().cpu().numpy())
   full=np.concatenate(parts,axis=1)
   for j,i in enumerate(ix):
    sl=slice(offset[i],offset[i+1]);pred[sl]=full[j,row[sl]]
   if a%128==0:print('infer',checkpoint.parent.name,checkpoint.stem,a,'of',len(ids),'seconds',round(time.time()-start,1),flush=True)
 assert np.isfinite(pred).all();peak=int(torch.cuda.max_memory_allocated());del model;torch.cuda.empty_cache()
 np.savez(outfile,prediction=pred,checkpoint_sha256=sha(checkpoint),peak_cuda_allocated_bytes=peak)
 return pred

def blend(base,p,reg,seq,alpha,route):
 if route=='global':return ((1-alpha)*base+alpha*p).astype('f')
 q=base.copy();use=reg[seq]==3;q[use]=(1-alpha)*base[use]+alpha*p[use];return q

def choose(data,p):
 base=data['base'];y=data['y'];seq=data['seq'];reg=data['reg'];ids=data['ids'];rows=[]
 for route in ROUTES:
  for alpha in ALPHAS:
   q=blend(base,p,reg,seq,alpha,route);s=score_stats(stats(y,q,seq)[ids].sum(0));rows.append({'route':route,'alpha':alpha,'score':s.tolist(),'mean':float(s.mean())})
 # Stable tie-breaking: alpha0/global first, so adding nothing wins exact ties.
 return max(rows,key=lambda x:x['mean']),rows

def frozen_cp(args,work):
 completed_pair(args.checkpoint_root,args.nseq,args.seed,args.epochs)
 paths={};sources={}
 control=ENSEMBLE/'static_control_v1.json';frozen_control=work/'static_control_frozen.json'
 if frozen_control.exists():assert sha(frozen_control)==sha(control)
 else:shutil.copy2(control,frozen_control)
 for kind in KINDS:
  src=args.checkpoint_root/f'{kind}_n{args.nseq}_s{args.seed}'/'best.pt';dst=work/f'{kind}_frozen.pt'
  if dst.exists():assert sha(dst)==sha(src),'source checkpoint changed after freeze'
  else:shutil.copy2(src,dst)
  paths[kind]=dst;sources[kind]={'source':str(src),'frozen':str(dst),'sha256':sha(dst),'manifest':json.loads(src.with_name('manifest.json').read_text()),'history':json.loads(src.with_name('history.json').read_text())}
 return paths,sources

def report_phase(work,split,data,preds,selection):
 seq=data['seq'];ids=data['ids'];reg=data['reg'];y=data['y'];moment={'static':stats(y,data['base'],seq)}
 for kind in KINDS:
  spec=selection[kind];q=blend(data['base'],preds[kind],reg,seq,spec['alpha'],spec['route']);moment[kind+'_blend']=stats(y,q,seq);moment[kind+'_alone']=stats(y,preds[kind],seq)
 scores={k:score_stats(v[ids].sum(0)).tolist() for k,v in moment.items()};deltas={};rng=np.random.RandomState(88741)
 for a,b in [('delta_blend','static'),('mingru_blend','static'),('delta_blend','mingru_blend'),('mingru256_blend','static'),('delta_blend','mingru256_blend')]:
  delta=float(np.mean(scores[a])-np.mean(scores[b]));boot=[]
  for _ in range(3000):
   draws=rng.choice(ids,len(ids),replace=True);boot.append(float((score_stats(moment[a][draws].sum(0))-score_stats(moment[b][draws].sum(0))).mean()))
  deltas[a+'__minus__'+b]={'delta':delta,'paired_sequence_ci95':np.quantile(boot,[.025,.975]).tolist()}
 result={'split':split,'selection':selection,'scores':scores,'comparisons':deltas,'by_regime':{str(g):{k:score_stats(v[ids[reg[ids]==g]].sum(0)).tolist() for k,v in moment.items()} for g in range(4)},'bootstrap':'3000 paired whole-sequence draws, conditional on frozen V1 choices','metric':'global clipped +/-2 weighted Pearson, abs(clipped y), true valid_m, mean2targets','caveat':'V1 scores and confidence intervals are selection/in-sample diagnostics, not held-out evidence; V2 is historically reused but excluded from this fit/selection.'}
 (work/f'{split}_results.json').write_text(json.dumps(result,indent=2));np.savez(work/f'{split}_moments.npz',**moment,ids=ids);print(json.dumps(result,indent=2),flush=True)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['prepare-v1','v1','v2'],required=True);ap.add_argument('--tag',default='confirmation4096_s71103');ap.add_argument('--checkpoint-root',type=Path,default=DELTA);ap.add_argument('--nseq',type=int,default=4096);ap.add_argument('--seed',type=int,default=71103);ap.add_argument('--epochs',type=int,default=4);ap.add_argument('--bs',type=int,default=4);ap.add_argument('--allow-v2',action='store_true');args=ap.parse_args()
 if args.phase=='prepare-v1':
  z=baseline('v1');print('Prepared V1-only static control, scored rows',len(z['seq']),flush=True);return
 work=HERE/args.tag;work.mkdir(exist_ok=True);lockpath=work/'selection_lock.json'
 if args.phase=='v1':
  assert not lockpath.exists(),'selection already locked; use a new tag only for a genuinely new predeclared experiment'
  paths,sources=frozen_cp(args,work);data=baseline('v1');preds={k:infer(path,data,work/f'v1_{k}_predictions.npz',args.bs) for k,path in paths.items()};selection={};grid={}
  for kind in KINDS:selection[kind],grid[kind]=choose(data,preds[kind])
  lock={'selection':selection,'grid':grid,'checkpoint_sources':sources,'static_control_sha256':sha(ENSEMBLE/'static_control_v1.json'),'protocol':{'alpha_grid':ALPHAS,'routes':ROUTES,'target_specific':False,'selection_split':'FULL V1 only,936sequences','checkpoint_selection':'best on192 V1 sequences during training; finalblend selected onFULL V1'},'v2_seen_by_this_evaluator':False}
  lockpath.write_text(json.dumps(lock,indent=2));report_phase(work,'v1',data,preds,selection)
 else:
  assert args.allow_v2,'V2 is deliberately gated by --allow-v2'
  lock=json.loads(lockpath.read_text());assert lock['static_control_sha256']==sha(ENSEMBLE/'static_control_v1.json');paths={k:Path(v['frozen']) for k,v in lock['checkpoint_sources'].items()}
  for k,path in paths.items():assert sha(path)==lock['checkpoint_sources'][k]['sha256']
  assert not (work/'v2_results.json').exists(),'V2 already evaluated; inspect saved results, do not retune against V2'
  data=baseline('v2');preds={k:infer(path,data,work/f'v2_{k}_predictions.npz',args.bs) for k,path in paths.items()};report_phase(work,'v2',data,preds,lock['selection'])
if __name__=='__main__':main()
