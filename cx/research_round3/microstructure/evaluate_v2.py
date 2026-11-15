"""One frozen V2 confirmation. No fitting, alpha choices or checkpoint selection.

Reuses verified original moments on untouched routes, re-infers every row on all
causally routed r3 sequences. Also applies identical residual to frozen ensemble.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TORCH_NT'):os.environ[k]='2'
os.environ['CX_FASTSCAN']='1'
import hashlib,json,time,sys
from pathlib import Path
import numpy as np
import torch
import lightgbm as lgb
from marked_flow import batch_features
from run import HERE,ROOT,CACHE,moments,score_moments
sys.path.insert(0,str(ROOT));from common import Net,load,splits


def causal_reg(x,clf):
    w=np.asarray(x[:99],np.float32);dw=np.abs(np.diff(w,axis=0));f=np.r_[w.mean(0),w.std(0),dw.mean(0),(dw>1e-6).mean(0)]
    return int(np.argmax(((f-clf['mu'])/clf['sd'])@clf['coef'].T+clf['b']))


def main():
    if (HERE/'v2_results.json').exists():raise RuntimeError('V2 confirmation already exists; refusing rerun')
    lock=json.loads((HERE/'selection_lock.json').read_text())
    for fn,h in lock['sha256'].items():assert hashlib.sha256((HERE/fn).read_bytes()).hexdigest()==h,fn
    for fn in ['verification.json']:
        assert (HERE/fn).is_file()
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.12)
    ckpath=ROOT/'runs/LE8TM_s700_last.pt';ck=torch.load(ckpath,map_location='cpu',weights_only=False)
    assert hashlib.sha256(ckpath.read_bytes()).hexdigest()==json.loads((HERE/'protocol.json').read_text())['backbone_sha256']
    model=Net(ck['dscale'],**ck['cfg']).cuda().eval();model.load_state_dict(ck['sd']);scale=np.asarray(ck['dscale'])
    X,Y=load('valid');M=np.load(ROOT/'data/valid_m.npy',mmap_mode='r');ids=np.sort(splits()['v2']);clf=np.load(ROOT/'runs/regime_clf.npz')
    reg=np.array([causal_reg(X[s],clf) for s in ids]);runpos=np.flatnonzero(reg==3)
    old=np.load(CACHE/'full_v2_moments.npz');oldpos={int(s):j for j,s in enumerate(old['seq'])}
    original=np.stack([old['moments'][0,oldpos[int(s)]] for s in ids])
    z=np.load(ROOT/'research_round2/delta_eval/baseline_v2.npz');key=z['seq'].astype(np.int64)*20000+z['row'];so=np.argsort(key);key=key[so]
    strong=np.zeros_like(original)
    for j,s in enumerate(ids):
        use=z['seq']==s;strong[j]=moments(z['y'][use],z['base'][use],np.ones(use.sum()))
    names=['original','hidden','ordinary','matched_gbm','conditional','strong_static','strong_hidden','strong_ordinary','strong_matched_gbm','strong_conditional']
    stats=np.stack([original.copy() for _ in range(5)]+[strong.copy() for _ in range(5)])
    ridge={k:dict(np.load(HERE/f'{k}_ridge_selected.npz')) for k in ['hidden','ordinary']}
    models={k:[lgb.Booster(model_file=str(HERE/f'{k}_target{t}.txt')) for t in range(2)] for k in ['ordinary','conditional']}
    selected=lock['selection'];t0=time.time();rows_scored=0;origerrors=[]
    with torch.inference_mode():
        for b in range(0,len(runpos),8):
            positions=runpos[b:b+8];bi=ids[positions];xx=np.asarray(X[bi],np.float32);mask=np.array(M[bi]);mask[:,:99]=False
            pf=np.empty((len(bi),20000,2),np.float32);hf=np.empty((len(bi),20000,192),np.float16);state=None
            for t in range(0,20000,1000):
                with torch.autocast('cuda',dtype=torch.bfloat16):out,state=model(torch.from_numpy(xx[:,t:t+1000]).cuda(),state)
                pf[:,t:t+1000]=out[...,:2].float().cpu().numpy();hf[:,t:t+1000]=model.last_o.float().cpu().numpy().astype(np.float16)
            pp=pf[mask];hh=hf[mask].astype(np.float32);yy=np.asarray(Y[bi])[mask]
            bases=[];conds=[]
            for j in range(len(bi)):
                u,c=batch_features(xx[j],scale);bases.append(u[mask[j]].astype(np.float16).astype(np.float32));conds.append(c[mask[j]].astype(np.float16).astype(np.float32))
            features={'hidden':np.c_[pp,hh],'ordinary':np.c_[pp,hh,np.concatenate(bases)],'conditional':np.c_[pp,hh,np.concatenate(conds)]}
            residuals={}
            for kind in ['hidden','ordinary']:
                r=ridge[kind];a=np.clip((features[kind]-r['mu'])/r['sd'],-6,6).astype(np.float64);a=np.c_[np.ones(len(a)),a]
                residuals[kind]=(a@r['beta'].T*float(r['alpha'])).astype(np.float32)
            for kind,dest in [('ordinary','matched_gbm'),('conditional','conditional')]:
                spec=lock['matched_gbm_control'] if dest=='matched_gbm' else selected['conditional']
                residuals[dest]=np.column_stack([m.predict(features[kind],num_iteration=spec['rounds'],num_threads=2) for m in models[kind]]).astype(np.float32)*spec['alpha']
            si,rr=np.nonzero(mask);wanted=bi[si].astype(np.int64)*20000+rr;at=np.searchsorted(key,wanted);assert np.array_equal(key[at],wanted)
            st=z['base'][so[at]];assert np.max(np.abs(z['y'][so[at]]-yy))<1e-6
            preds=[pp]+[pp+residuals[k] for k in ['hidden','ordinary','matched_gbm','conditional']]+[st]+[st+residuals[k] for k in ['hidden','ordinary','matched_gbm','conditional']]
            for j,pos in enumerate(positions):
                use=si==j
                for k,p in enumerate(preds):stats[k,pos]=moments(yy[use],p[use],np.ones(use.sum()))
                origerrors.append(float(np.max(np.abs(stats[0,pos]-original[pos]))))
            rows_scored+=len(yy)
            if b%64==0:print('V2',b,len(runpos),'seconds',round(time.time()-t0,1),flush=True)
    bootpairs=[(4,0),(4,1),(4,2),(4,3),(9,5),(9,7),(9,8)]
    result={'scope':'One frozen fullV2 confirmation; 937sequences allscoredrows, only causalr3 route modified',
        'scored_rows_total':int(len(z['seq'])),'scored_rows_reinferred':rows_scored,'causal_r3_sequences':len(runpos),
        'selection':selected,'scores':{name:float(score_moments(stats[k].sum(0))) for k,name in enumerate(names)},
        'regime_scores':{str(r):{name:float(score_moments(stats[k,reg==r].sum(0))) for k,name in enumerate(names)} for r in range(4)},
        'differences':{},'seconds':time.time()-t0,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
        'original_moments_max_error_on_reinference':max(origerrors),
        'caveats':['V2 historically reused but not used for any newfit/selection here.','Bootstrap conditional on selected models, not multiple-testing corrected.','Sample160rows/sequence used forfit/V1selection; V2 includes every scoredrow.','Legacy unmix/mask assets reused; lineage is not newly purified endtoend.','Clustering below is posthocdiagnosis only, never inference.']}
    rng=np.random.default_rng(83109)
    draws=rng.integers(0,len(ids),size=(3000,len(ids)))
    for a,b in bootpairs:
        delta=float(score_moments(stats[a].sum(0))-score_moments(stats[b].sum(0)))
        drawscores=[float(score_moments(stats[a,ix].sum(0))-score_moments(stats[b,ix].sum(0))) for ix in draws]
        result['differences'][names[a]+'__minus__'+names[b]]={'delta':delta,'paired_sequence_ci95':np.quantile(drawscores,[.025,.975]).tolist()}
    clpath=ROOT/'data/lt_cluster_valid.npy'
    if clpath.exists():
        cl=np.load(clpath)[ids];result['posthoc_r3_cluster']={str(k):{'sequences':int(((cl==k)&(reg==3)).sum()),'scores':{names[j]:float(score_moments(stats[j,(cl==k)&(reg==3)].sum(0))) for j in [0,2,4,5,7,9]}} for k in np.unique(cl[reg==3])}
    result['lock_sha256']=hashlib.sha256((HERE/'selection_lock.json').read_bytes()).hexdigest()
    np.savez_compressed(HERE/'v2_moments.npz',stats=stats,names=names,seq=ids,regime=reg)
    (HERE/'v2_results.json').write_text(json.dumps(result,indent=2));print('FINISHED',json.dumps(result),flush=True)

if __name__=='__main__':main()
