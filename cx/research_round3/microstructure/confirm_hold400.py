"""Independent-from-current-fit hold400 check, fixed models and residual weights.
Uniform and train_pm weights are diagnostics, not true-mask challenge scores.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TORCH_NT'):os.environ[k]='2'
os.environ['CX_FASTSCAN']='1'
import json,hashlib,time,sys
import numpy as np
import torch
import lightgbm as lgb
from run import HERE,ROOT,CACHE,moments,score_moments
from marked_flow import batch_features
from evaluate_v2 import causal_reg
sys.path.insert(0,str(ROOT/'research_round2/ensemble'))
from run_conditional_ensemble import FAMILIES,static_apply
sys.path.insert(0,str(ROOT));from common import Net,load,splits


def main():
    if (HERE/'hold400_results.json').exists():raise RuntimeError('Hold check already exists')
    start=time.time();lock=json.loads((HERE/'selection_lock.json').read_text());digest=hashlib.sha256((HERE/'selection_lock.json').read_bytes()).hexdigest()
    for fn,h in lock['sha256'].items():assert hashlib.sha256((HERE/fn).read_bytes()).hexdigest()==h
    old=np.load(ROOT/'research_round2/ensemble/train_holdout_moments.npz');hold=np.sort(splits()['hold']);assert np.array_equal(hold,old['holdout'])
    trids=np.load(CACHE/'seq.npy')[np.load(CACHE/'split.npy')==0];assert len(np.intersect1d(hold,trids))==0
    X,Y=load('train');PM=np.load(ROOT/'data/train_pm.npy',mmap_mode='r');clf=np.load(ROOT/'runs/regime_clf.npz');reg=np.array([causal_reg(X[s],clf) for s in hold]);assert np.array_equal(reg,old['regime'])
    positions=np.flatnonzero(reg==3);P=np.zeros((len(positions),20000,3,2),np.float32)
    for j,(family,names) in enumerate(FAMILIES.items()):
        for name in names:
            with np.load(f'/dev/shm/q_{name}.npz') as z:P[:,:,j]+=z['h'][positions].astype(np.float32)/len(names)
        print('loaded',family,flush=True)
    cfgfile=ROOT/'research_round2/delta_eval/confirmation4096_s71103/static_control_frozen.json';cfg=json.loads(cfgfile.read_text())
    assert hashlib.sha256(cfgfile.read_bytes()).hexdigest()==str(np.load(ROOT/'research_round2/delta_eval/baseline_v2.npz')['control_sha256'])
    ckpath=ROOT/'runs/LE8TM_s700_last.pt';ck=torch.load(ckpath,map_location='cpu',weights_only=False);scale=np.asarray(ck['dscale'])
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.12);model=Net(scale,**ck['cfg']).cuda().eval();model.load_state_dict(ck['sd'])
    r=dict(np.load(HERE/'ordinary_ridge_selected.npz'))
    models={k:[lgb.Booster(model_file=str(HERE/f'{k}_target{t}.txt')) for t in range(2)] for k in ['ordinary','conditional']}
    names=['static','ordinary','matched_gbm','conditional'];stats={typ:np.stack([old[typ+'_static'].copy() for _ in names]) for typ in ['uniform','pseudo']};errors=[]
    with torch.inference_mode():
        for b in range(0,len(positions),8):
            pos=positions[b:b+8];bi=hold[pos];xx=np.asarray(X[bi],np.float32);pf=np.empty((len(bi),20000,2),np.float32);hf=np.empty((len(bi),20000,192),np.float16);state=None
            for t in range(0,20000,1000):
                with torch.autocast('cuda',dtype=torch.bfloat16):out,state=model(torch.from_numpy(xx[:,t:t+1000]).cuda(),state)
                pf[:,t:t+1000]=out[...,:2].float().cpu().numpy();hf[:,t:t+1000]=model.last_o.float().cpu().numpy().astype(np.float16)
            for j,s in enumerate(bi):
                p=pf[j,99:];h=hf[j,99:].astype(np.float32);u,c=batch_features(xx[j],scale);xu=np.c_[p,h,u[99:].astype(np.float16).astype(np.float32)];xc=np.c_[p,h,c[99:].astype(np.float16).astype(np.float32)]
                a=np.clip((xu-r['mu'])/r['sd'],-6,6).astype(np.float64);rd=(np.c_[np.ones(len(a)),a]@r['beta'].T*float(r['alpha'])).astype(np.float32)
                dd={}
                for kind,features,dest in [('ordinary',xu,'matched_gbm'),('conditional',xc,'conditional')]:
                    spec=lock['matched_gbm_control'] if dest=='matched_gbm' else lock['selection']['conditional']
                    dd[dest]=np.column_stack([m.predict(features,num_iteration=spec['rounds'],num_threads=2) for m in models[kind]]).astype(np.float32)*spec['alpha']
                base=static_apply(P[b+j],np.array([3]),np.zeros(20000,int),cfg['static'])[99:];yy=np.asarray(Y[s,99:]);preds=[base,base+rd,base+dd['matched_gbm'],base+dd['conditional']]
                for typ,weight in [('uniform',np.ones(19901)),('pseudo',np.asarray(PM[s,99:],np.float64))]:
                    for k,pr in enumerate(preds):stats[typ][k,pos[j]]=moments(yy,pr,weight)
                    errors.append(float(np.max(np.abs(stats[typ][0,pos[j]]-old[typ+'_static'][pos[j]]))))
            if b%48==0:print('hold',b,len(positions),'seconds',round(time.time()-start,1),flush=True)
    assert max(errors)<1e-6;assert hashlib.sha256((HERE/'selection_lock.json').read_bytes()).hexdigest()==digest
    result={'lock_sha256':digest,'count':400,'causal_r3_count':len(positions),'holdout_fit_intersection':0,'static_moment_error':max(errors),'results':{},'seconds':time.time()-start,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
        'caveats':['Train true scoring mask unavailable; uniform and train_pm scores are diagnostics.','Hold400 is excluded from current fitting but historically reused.','No coefficient, formula, alpha, route, or estimator selected afterV2.']}
    rng=np.random.default_rng(83111);draws=rng.integers(0,400,size=(3000,400))
    for typ,ss in stats.items():
        result['results'][typ]={'scores':{n:float(score_moments(ss[k].sum(0))) for k,n in enumerate(names)},'differences':{}}
        for a,b in [(1,0),(2,0),(3,0),(3,1),(3,2)]:
            ds=[float(score_moments(ss[a,ix].sum(0))-score_moments(ss[b,ix].sum(0))) for ix in draws]
            result['results'][typ]['differences'][names[a]+'__minus__'+names[b]]={'delta':float(score_moments(ss[a].sum(0))-score_moments(ss[b].sum(0))),'paired_sequence_ci95':np.quantile(ds,[.025,.975]).tolist()}
    np.savez_compressed(HERE/'hold400_moments.npz',**stats,names=names,seq=hold,regime=reg)
    (HERE/'hold400_results.json').write_text(json.dumps(result,indent=2));print('FINISHED',json.dumps(result),flush=True)

if __name__=='__main__':main()
