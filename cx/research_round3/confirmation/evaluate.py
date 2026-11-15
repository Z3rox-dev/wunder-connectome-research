"""Three-stage frozen confirmation of ordinary Net checkpoint families.

v1: fit624 checkpoints -> only V1-tune312; select identical global blend grids.
freeze-final: register full-V1 refits of selected family and matched control.
v2: requires both immutable locks and explicit --allow-v2; reuse V1 alphas.
Importing this module never opens data, model checkpoints, or V2 artifacts.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):
 os.environ[key]='1'
os.environ['CX_FASTSCAN']='1'
import argparse,ast,hashlib,json,re,shutil,time
from pathlib import Path
import numpy as np
ROOT=Path('/workspace/cx');HERE=Path(__file__).resolve().parent
BASELINE=ROOT/'research_round2/delta_eval'
STATIC=ROOT/'research_round2/ensemble/static_control_v1.json'
PROTOCOL=ROOT/'research_round3/finetune/protocol.json'
ALPHAS=[0.,.05,.1,.25,.5,1.]
CONTROLS=['original','full_ft','head_only']
CANDIDATES=['l2sp','b2p','combined']


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()


def write_json(path,obj):
 path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)


def configuration(path):
 d=json.loads(Path(path).read_text());assert isinstance(d,dict) and len(d)>=2
 for name,paths in d.items():
  assert re.fullmatch('[a-z][a-z0-9_]*',name),name
  assert isinstance(paths,list) and len(paths)==2,'Each family must contain exactly two parent checkpoints'
  for p in paths:assert Path(p).is_file(),p
 return {n:[Path(p).resolve() for p in pp] for n,pp in d.items()}


def training_ids():
 p=json.loads(PROTOCOL.read_text());fit=np.asarray(p['fit_indices'],np.int64);tune=np.asarray(p['tune_indices'],np.int64)
 assert len(fit)==624 and len(tune)==312 and not set(fit)&set(tune)
 return fit,tune


def assets():
 paths=[Path(__file__),ROOT/'common.py',ROOT/'runs/regime_clf.npz',STATIC,PROTOCOL]
 paths += [ROOT/'runs'/f'pnl_{name}.pt' for name in ['22_33','33_44','74_85','85_96']]
 return {str(p):sha(p) for p in paths}


def verify_assets(frozen):
 for p,h in frozen.items():assert sha(p)==h,'Changed frozen asset: '+p


def recipe(m):
 anchor=m.get('anchor',0.)
 anchor=float(anchor) if isinstance(anchor,(float,int)) else float(m.get('lambda',0.))
 return {'source_sha256':m['source_sha256'],'seed':int(m['seed']),
         'anchor':anchor,'alpha':float(m.get('alpha',0.)),
         'head_only':bool(m.get('head_only',False)),
         'epochs':int(m.get('epochs',3)),'batch_size':int(m.get('batch_size',8)),
         'chunk_length':int(m.get('chunk_length',1000)),
         'optimizer':m.get('optimizer','')}


def freeze_groups(config,work,phase,expected_fit,selection=None):
 import torch
 out={};parent_set=None
 for name,paths in config.items():
  out[name]=[]
  for j,path in enumerate(paths):
   digest=sha(path);ck=torch.load(path,map_location='cpu',weights_only=False)
   assert set(['cfg','dscale','sd']).issubset(ck),'Only standard Net checkpoints supported'
   assert ck.get('kind','mingru') not in ['delta','mingru256'],'Custom builders require separate evaluator'
   if name=='original':
    log=ROOT/'logs'/(path.stem.removesuffix('_last')+'.log')
    line=next(t for t in log.read_text().splitlines() if t.startswith('Namespace('))
    expr=ast.parse(line[:line.rfind(')')+1],mode='eval').body
    argv={v.arg:ast.literal_eval(v.value) for v in expr.keywords}
    for k,v in {'kd':0.,'vrep':0,'validonly':'','init':'','look':'','subset':''}.items():assert argv[k]==v,(k,argv[k])
    assert path.stem.endswith('_last'),'Original must be fixed final Train-only checkpoint'
    m={'source_checkpoint':str(path),'source_sha256':digest,'seed':argv['seed'],'epochs':0,'batch_size':argv['bs'],'chunk_length':argv['chunk'],'optimizer':'original Train-only checkpoint, unchanged','fit_indices':[],'original':True,'source_log':str(log),'source_log_sha256':sha(log)}
    hist=[{'epoch':0}]
   else:
    m=ck['manifest'];assert sorted(m['fit_indices'])==sorted(expected_fit.tolist()),(name,'wrong training partition')
    assert len(m['fit_indices'])==len(set(m['fit_indices']))
    hist=ck.get('history',[]);assert hist and hist[-1]['epoch']==3,(name,'must be fixed epoch3 checkpoint')
   r=recipe(m)
   if selection is not None:
    prior={a['recipe']['source_sha256']:a['recipe'] for a in selection['groups'][name]}
    assert r['source_sha256'] in prior,(name,'new parent source')
    assert r==prior[r['source_sha256']],(name,'refit recipe changed',r,prior[r['source_sha256']])
   dst=work/f'{phase}_checkpoints'/f'{name}_{j}.pt';dst.parent.mkdir(exist_ok=True)
   if dst.exists():assert sha(dst)==digest,'Frozen destination collision'
   else:shutil.copy2(path,dst)
   assert sha(path)==digest and sha(dst)==digest,'Source changed while freezing'
   out[name].append({'source':str(path),'frozen':str(dst),'sha256':digest,
       'recipe':r,'manifest':m,'checkpoint_epoch':int(hist[-1]['epoch'])})
   del ck
  parents={a['recipe']['source_sha256'] for a in out[name]};assert len(parents)==2,'two distinct parent backbones required'
  if parent_set is None:parent_set=parents
  else:assert parents==parent_set,'All families must use identical two parent sources'
 return out


def baseline(split,ids=None):
 # Called only inside an authorized phase; never eager-load baseline_v2.
 with np.load(BASELINE/f'baseline_{split}.npz') as z:
  assert str(z['control_sha256'])==sha(STATIC),'Static control changed'
  original_ids=z['ids'];seq=z['seq'];mask=np.ones(len(seq),bool) if ids is None else np.isin(seq,ids)
  chosen=original_ids if ids is None else np.asarray(ids)
  assert set(chosen)<=set(original_ids)
  data={n:np.array(z[n][mask]) for n in ['seq','row','y','base']}
  data['reg']=np.array(z['reg']);data['ids']=np.sort(chosen);data['control_sha256']=str(z['control_sha256'])
 assert np.array_equal(np.unique(data['seq']),data['ids'])
 assert np.all(data['seq'][1:]>=data['seq'][:-1]) and np.all(data['row']>=99)
 data['layout_sha256']=hashlib.sha256(data['seq'].tobytes()+data['row'].tobytes()).hexdigest()
 return data


def moments(y,p,seq,ids):
 y=np.clip(np.asarray(y),-2,2).astype(np.float64);p=np.clip(np.asarray(p),-2,2).astype(np.float64)
 out=np.empty((len(ids),2,6),np.float64)
 for k in range(2):
  w=abs(y[:,k]);values=[w,w*y[:,k],w*p[:,k],w*y[:,k]*y[:,k],w*p[:,k]*p[:,k],w*y[:,k]*p[:,k]]
  for j,v in enumerate(values):out[:,k,j]=np.bincount(seq,weights=v,minlength=1873)[ids]
 return out


def correlations(total):
 w,y,p,yy,pp,yp=np.moveaxis(total,-1,0)
 return (yp-y*p/w)/np.sqrt(np.maximum(yy-y*y/w,1e-30)*np.maximum(pp-p*p/w,1e-30))


def infer(member,data,path,batch_size):
 if path.exists():
  with np.load(path) as z:
   assert str(z['checkpoint_sha256'])==member['sha256']
   assert str(z['layout_sha256'])==data['layout_sha256']
   assert np.array_equal(z['seq'],data['seq']) and np.array_equal(z['row_index'],data['row'])
   return np.array(z['prediction'])
 import sys,torch
 sys.path.insert(0,str(ROOT));from common import Net
 torch.set_num_threads(1);total=torch.cuda.get_device_properties(0).total_memory
 torch.cuda.set_per_process_memory_fraction(min(.9,2.5*1024**3/total))
 ck=torch.load(member['frozen'],map_location='cpu',weights_only=False)
 model=Net(ck['dscale'],**ck['cfg']).cuda().eval();model.load_state_dict(ck['sd']);model.requires_grad_(False)
 X=np.load(ROOT/'data/valid_x.npy',mmap_mode='r');ids=data['ids'];seq=data['seq'];row=data['row']
 pred=np.empty((len(seq),2),np.float32);counts=np.bincount(seq,minlength=1873);offset=np.r_[0,np.cumsum(counts)];start=time.time()
 with torch.inference_mode():
  for a in range(0,len(ids),batch_size):
   idx=ids[a:a+batch_size];x=torch.from_numpy(np.asarray(X[idx],np.float32)).cuda();state=None
   if getattr(model,'tick',0):model.tick_r=torch.tensor(data['reg'][idx],device='cuda').long()
   for t in range(0,20000,1000):
    with torch.autocast('cuda',dtype=torch.bfloat16):o,state=model(x[:,t:t+1000],state)
    p=o[...,:2].float().cpu().numpy()
    for j,i in enumerate(idx):
     startrow,endrow=int(offset[i]),int(offset[i+1]);rr=row[startrow:endrow];take=np.flatnonzero((rr>=t)&(rr<t+1000))
     if len(take):pred[startrow+take]=p[j,rr[take]-t]
   if a%128==0:print('infer',Path(member['source']).parent.name,a,len(ids),'seconds',round(time.time()-start,1),flush=True)
 assert np.isfinite(pred).all();peak=int(torch.cuda.max_memory_allocated());del model,ck;torch.cuda.empty_cache()
 np.savez(path,prediction=pred,seq=seq,row_index=row,checkpoint_sha256=member['sha256'],layout_sha256=data['layout_sha256'],peak_gpu_bytes=peak)
 return pred


def group_predictions(groups,data,work,split,bs):
 preds={};work.mkdir(exist_ok=True)
 for name,members in groups.items():
  arrays=[]
  for member in members:
   path=work/f'{split}_member_{member["sha256"][:20]}.npz';arrays.append(infer(member,data,path,bs))
  preds[name]=np.mean(arrays,axis=0,dtype=np.float32)
  np.savez(work/f'{split}_{name}_pair_predictions.npz',prediction=preds[name],seq=data['seq'],row_index=data['row'],member_sha256=np.array([m['sha256'] for m in members]),layout_sha256=data['layout_sha256'])
 return preds


def choose(data,p):
 rows=[]
 for alpha in ALPHAS:
  blend=(data['base']+alpha*(p-data['base'])).astype(np.float32)
  s=correlations(moments(data['y'],blend,data['seq'],data['ids']).sum(0))
  rows.append({'alpha':alpha,'score':s.tolist(),'mean':float(s.mean())})
 return max(rows,key=lambda a:(a['mean'],-a['alpha'])),rows


def compare(data,preds,selection,work,split,control_name,bootstrap=3000):
 ids=data['ids'];stat={'static':moments(data['y'],data['base'],data['seq'],ids)}
 for name,p in preds.items():
  stat[name+'_pair']=moments(data['y'],p,data['seq'],ids)
  alpha=selection[name]['alpha'];blend=(data['base']+alpha*(p-data['base'])).astype(np.float32)
  stat[name+'_blend']=moments(data['y'],blend,data['seq'],ids)
  np.savez(work/f'{split}_{name}_blend_predictions.npz',prediction=blend,seq=data['seq'],row_index=data['row'],alpha=alpha,layout_sha256=data['layout_sha256'])
 scores={k:{'targets':correlations(s.sum(0)).tolist(),'mean':float(correlations(s.sum(0)).mean())} for k,s in stat.items()}
 pairs=[]
 for name in preds:
  pairs += [(name+'_pair','static'),(name+'_blend','static')]
  if name!=control_name:pairs += [(name+'_pair',control_name+'_pair'),(name+'_blend',control_name+'_blend')]
 # Identical paired sequence draws for every comparison.
 rng=np.random.RandomState(82103);bscores={k:[] for k in stat}
 for start in range(0,bootstrap,100):
  draw=rng.randint(len(ids),size=(min(100,bootstrap-start),len(ids)))
  for k,s in stat.items():bscores[k].extend(correlations(s[draw].sum(1)).mean(-1).tolist())
 diffs={}
 for a,b in pairs:
  d=np.asarray(bscores[a])-np.asarray(bscores[b]);diffs[a+'__minus__'+b]={'delta':scores[a]['mean']-scores[b]['mean'],'ci95':np.quantile(d,[.025,.975]).tolist()}
 byreg={str(r):{k:float(correlations(s[data['reg'][ids]==r].sum(0)).mean()) for k,s in stat.items()}for r in range(4)}
 result={'split':split,'control_name':control_name,'sequences':len(ids),'scored_rows':len(data['seq']),'scores':scores,'comparisons':diffs,'by_causal_regime':byreg,'selection':selection,'bootstrap':f'{bootstrap} paired whole-sequence draws, conditional on frozen choices','metric':'clip y,p +/-2; abs(clipped y); global per-target Pearson; mean two targets','caveat':'V1-tune excluded from candidate training but strong static readout was fit on fullV1; shared control limitation. V2 historically reused by project. CI does not include training or search variability.'}
 np.savez(work/f'{split}_moments.npz',**stat,seq=ids,causal_regime=data['reg'][ids])
 write_json(work/f'{split}_results.json',result);return result


def phase_v1(args,work):
 assert not (work/'selection_lock.json').exists(),'Selection already locked'
 fit,tune=training_ids();config=configuration(args.config);shared=assets()
 groups=freeze_groups(config,work,'selection',fit)
 data=baseline('v1',tune);preds=group_predictions(groups,data,work,'v1',args.bs)
 verify_assets(shared)
 choice={};grid={}
 for name,p in preds.items():choice[name],grid[name]=choose(data,p)
 assert set(config)==set(CONTROLS+CANDIDATES),'Predeclared six-family comparison required'
 pair_scores={n:float(correlations(moments(data['y'],p,data['seq'],data['ids']).sum(0)).mean()) for n,p in preds.items()}
 control_name=max(CONTROLS,key=lambda n:pair_scores[n]);best=max(CANDIDATES,key=lambda n:pair_scores[n])
 lock={'phase':'selection','groups':groups,'selection':choice,'grid':grid,'selected_family':best,'control_name':control_name,'pair_scores':pair_scores,
       'candidate_beats_control_on_selection':pair_scores[best]>pair_scores[control_name],
       'selection_ids':tune.tolist(),'training_ids':fit.tolist(),'asset_sha256':shared,'config_sha256':sha(args.config),
       'policy':{'alphas':ALPHAS,'route':'global only','target_specific':False,'family':'highest V1-tune pair mean among l2sp/b2p/combined; strongest control by pair mean among original/full_ft/head_only','final_refit':'selected family + strongest control, both two same parents; all936V1, identical fixed epoch3 and recipe; original, if selected as control, remains unchanged; no alpha re-selection'},
       'V2_opened':False}
 write_json(work/'selection_lock.json',lock)
 result=compare(data,preds,choice,work,'v1',control_name);print(json.dumps({'selected_family':best,'control_name':control_name,'pair_scores':pair_scores,'selection':choice,'scores':result['scores']},indent=2),flush=True)


def phase_freeze(args,work):
 path=work/'selection_lock.json';selection=json.loads(path.read_text());verify_assets(selection['asset_sha256'])
 assert not (work/'final_checkpoint_lock.json').exists(),'Final checkpoints already frozen'
 for members in selection['groups'].values():
  for m in members:assert sha(m['frozen'])==m['sha256'],'Selection checkpoint changed'
 config=configuration(args.config);expected={selection['control_name'],selection['selected_family']}
 assert set(config)==expected,('Final refit must contain exactly selected family and control',expected)
 fit,tune=training_ids();all_v1=np.sort(np.concatenate((fit,tune)))
 groups=freeze_groups(config,work,'final',all_v1,selection)
 lock={'phase':'final_refit','groups':groups,'selection_lock_sha256':sha(path),'selection':{n:selection['selection'][n] for n in config},'selected_family':selection['selected_family'],'control_name':selection['control_name'],'fit_ids':all_v1.tolist(),'asset_sha256':selection['asset_sha256'],'config_sha256':sha(args.config),'V2_opened':False,'note':'No refit predictions or labels were read to choose alphas; alphas copied verbatim from train624 -> tune312 selection.'}
 write_json(work/'final_checkpoint_lock.json',lock);print(json.dumps({'frozen_groups':list(groups),'selection':lock['selection'],'V2_opened':False},indent=2))


def phase_v2(args,work):
 assert args.allow_v2,'V2 requires explicit --allow-v2 after root freezes final checkpoints'
 assert not (work/'v2_results.json').exists(),'V2 already evaluated; do not retune'
 final=json.loads((work/'final_checkpoint_lock.json').read_text());assert sha(work/'selection_lock.json')==final['selection_lock_sha256'];verify_assets(final['asset_sha256'])
 for members in final['groups'].values():
  for m in members:assert sha(m['frozen'])==m['sha256'],'Final checkpoint changed'
 # This is the first possible V2 baseline/label read in this execution.
 data=baseline('v2');preds=group_predictions(final['groups'],data,work,'v2',args.bs)
 result=compare(data,preds,final['selection'],work,'v2',final['control_name']);print(json.dumps(result,indent=2),flush=True)


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['v1','freeze-final','v2'],required=True)
 ap.add_argument('--config',type=Path);ap.add_argument('--tag',required=True);ap.add_argument('--bs',type=int,default=8);ap.add_argument('--allow-v2',action='store_true');args=ap.parse_args()
 assert re.fullmatch('[a-zA-Z0-9_]+',args.tag);work=HERE/args.tag;work.mkdir(exist_ok=True)
 if args.phase!='v2':assert args.config is not None,'Config required'
 if args.phase=='v1':phase_v1(args,work)
 elif args.phase=='freeze-final':phase_freeze(args,work)
 else:phase_v2(args,work)

if __name__=='__main__':main()
