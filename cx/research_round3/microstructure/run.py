"""Fit-only conditional marked-flow residual experiment, no V2 access.

Cache split0=Train,1=V1fit,2=V1select,3=V2. Only first three are loaded.
Two CPU threads, compact f16 features, fixed candidate grid before fitting.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='2'
import json,sys,time,hashlib
from pathlib import Path
import numpy as np
import lightgbm as lgb
from marked_flow import batch_features,MarkedFlow,TAUS,RECENT
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];CACHE=ROOT/'research_round2/joint_head'
sys.path.insert(0,str(ROOT))
from common import wcorr_np


def moments(y,p,w):
    y=np.clip(y,-2,2).astype(np.float64);p=np.clip(p,-2,2).astype(np.float64)
    ww=np.abs(y)*w[:,None]
    return np.stack([ww.sum(0),(ww*y).sum(0),(ww*p).sum(0),(ww*y*y).sum(0),(ww*p*p).sum(0),(ww*y*p).sum(0)],axis=-1)

def score_moments(s):
    w,sy,sp,syy,spp,syp=s.T
    return ((syp-sy*sp/w)/np.sqrt((syy-sy*sy/w)*(spp-sp*sp/w))).mean()

def metric(y,p,w,extra=None):
    return score_moments(moments(y,p,w)+(0 if extra is None else extra))


def select_data():
    split=np.load(CACHE/'split.npy');reg=np.load(CACHE/'regime.npy');keep=np.flatnonzero((split<3)&(reg==3))
    result={k:np.asarray(np.load(CACHE/f'{k}.npy',mmap_mode='r')[keep]) for k in ['h','pred','y','seq','row','weight']}
    result['split']=split[keep];result['cache_indices']=keep
    return result


def prepare(data):
    out=HERE/'features.npz'
    if out.exists():return dict(np.load(out))
    import torch
    ck=torch.load(ROOT/'runs/LE8TM_s700_last.pt',map_location='cpu',weights_only=False)
    scale=np.asarray(ck['dscale'],np.float32)
    xx={0:np.load(ROOT/'data/train_x.npy',mmap_mode='r'),1:np.load(ROOT/'data/valid_x.npy',mmap_mode='r')}
    baseline=[];candidate=[];start=time.time()
    for j,(sid,sp,rows) in enumerate(zip(data['seq'],data['split'],data['row'])):
        x=np.asarray(xx[0 if sp==0 else 1][sid],np.float32)
        a,b=batch_features(x,scale);baseline.append(a[rows].astype(np.float16));candidate.append(b[rows].astype(np.float16))
        if j%100==0:print('extract',j,len(data['seq']),round(time.time()-start,1),flush=True)
    ans={'ordinary':np.stack(baseline),'conditional':np.stack(candidate),'scale':scale,'cache_indices':data['cache_indices']}
    np.savez(out,**ans);return ans


def main():
    start=time.time();HERE.mkdir(exist_ok=True,parents=True)
    protocol={'hypothesis':'Causal past-only inter-instrument marked event co-occurrence helps r3 beyond ordinary marked flows and frozen hidden state.',
        'sources':['https://arxiv.org/abs/2209.10334','https://arxiv.org/abs/2112.13213','https://arxiv.org/abs/1809.08060'],
        'split':'Exact joint_head cache: split0 Train512; split1 V1fit624; split2 V1select312; split3 never loaded here. Restrict all fits to r3.',
        'taus':TAUS,'recent_rows_excluding_current':RECENT,'ridges':[.01,.1,1.,10.],
        'lgb_rounds':[40,100,250],'alpha':[0.,.1,.25,.5,1.],
        'lgb_params':{'objective':'regression','learning_rate':.025,'num_leaves':15,'min_data_in_leaf':600,'lambda_l2':20.,'max_bin':63,'feature_fraction':.8,'bagging_fraction':.8,'bagging_freq':1,'num_threads':2,'verbosity':-1,'seed':83103},
        'fit_weight':'cache inclusion weight; V1-fit multiplied by3, true |clipped target| per target; no epsilon floor',
        'backbone_sha256':hashlib.sha256((ROOT/'runs/LE8TM_s700_last.pt').read_bytes()).hexdigest(),
        'causality':'i0 trade event x109<-5; i1 trade-block-change proxy. Categories depend solely on previous8rows. Anonymous trade marks are standardized raw differences, not identified signed order sizes.',
        'candidate_dimensions':{'context':14,'ordinary':48,'conditional':192,'hidden':192,'prediction':2},
        'selection_metric':'Global pooled metric on all V1-select regimes; only r3 predictions change; sampling inclusion weights retained',
        'no_new_gpu':True,'v2_read':False}
    (HERE/'protocol.json').write_text(json.dumps(protocol,indent=2))
    d=select_data();f=prepare(d);assert np.array_equal(f['cache_indices'],d['cache_indices'])
    n=len(d['seq'])*160;sp=np.repeat(d['split'],160);tr=sp<2;va=sp==2
    y=d['y'].reshape(n,2).clip(-2,2);p=d['pred'].reshape(n,2);w=d['weight'].reshape(n).astype(np.float64)
    wfit=w*np.where(sp==1,3.,1.);h=d['h'].reshape(n,192).astype(np.float32)
    kinds={'hidden':np.c_[p,h], 'ordinary':np.c_[p,h,f['ordinary'].reshape(n,-1).astype(np.float32)],'conditional':np.c_[p,h,f['conditional'].reshape(n,-1).astype(np.float32)]}
    cache_sp=np.load(CACHE/'split.npy');cache_reg=np.load(CACHE/'regime.npy');other=(cache_sp==2)&(cache_reg!=3)
    oy=np.asarray(np.load(CACHE/'y.npy',mmap_mode='r')[other]).reshape(-1,2)
    op=np.asarray(np.load(CACHE/'pred.npy',mmap_mode='r')[other]).reshape(-1,2)
    ow=np.asarray(np.load(CACHE/'weight.npy',mmap_mode='r')[other]).reshape(-1)
    extra=moments(oy,op,ow)
    records=[];best={};preds={};base=metric(y[va],p[va],w[va],extra);baser3=metric(y[va],p[va],w[va]);print('baseline globalV1',base,'r3',baser3,'fitrows',tr.sum(),'selectrows',va.sum(),flush=True)
    for kind,x in kinds.items():
        mu=x[tr].mean(0);sd=x[tr].std(0)+1e-5;z=np.clip((x-mu)/sd,-6,6).astype(np.float64);z=np.c_[np.ones(n),z]
        for lam in protocol['ridges']:
            corrections=np.zeros((va.sum(),2),np.float32);betas=[]
            for k in range(2):
                wt=np.abs(y[tr,k])*wfit[tr];total=wt.sum();a=z[tr];g=(a*wt[:,None]).T@a/total;b=(a*wt[:,None]).T@(y[tr,k]-p[tr,k])/total
                pen=lam*np.maximum(np.diag(g),1e-5);pen[0]=lam*.1;beta=np.linalg.solve(g+np.diag(pen),b)
                corrections[:,k]=z[va]@beta;betas.append(beta)
            for alpha in protocol['alpha']:
                pp=p[va]+alpha*corrections;score=float(metric(y[va],pp,w[va],extra));rec={'kind':kind,'method':'ridge','lambda':lam,'alpha':alpha,'v1_global':score,'v1_r3':float(metric(y[va],pp,w[va])),'delta':score-base};records.append(rec)
                if kind not in best or score>best[kind]['v1_global']:
                    best[kind]=rec;preds[kind]=p[va]+alpha*corrections
                    np.savez(HERE/f'{kind}_ridge_selected.npz',mu=mu,sd=sd,beta=np.stack(betas),alpha=alpha)
        models=[]
        for k in range(2):
            ds=lgb.Dataset(x[tr],label=y[tr,k]-p[tr,k],weight=np.abs(y[tr,k])*wfit[tr])
            m=lgb.train(protocol['lgb_params'],ds,num_boost_round=max(protocol['lgb_rounds']));models.append(m);m.save_model(str(HERE/f'{kind}_target{k}.txt'))
        for rounds in protocol['lgb_rounds']:
            corrections=np.column_stack([m.predict(x[va],num_iteration=rounds,num_threads=2) for m in models])
            for alpha in protocol['alpha']:
                pp=p[va]+alpha*corrections;score=float(metric(y[va],pp,w[va],extra));rec={'kind':kind,'method':'lgb','rounds':rounds,'alpha':alpha,'v1_global':score,'v1_r3':float(metric(y[va],pp,w[va])),'delta':score-base};records.append(rec)
                if score>best[kind]['v1_global']:best[kind]=rec;preds[kind]=p[va]+alpha*corrections
        print('selected',best[kind],flush=True)
    result={'baseline_global_v1':base,'baseline_r3_v1':baser3,'selected':best,'grid':records,'seconds':time.time()-start,'v2_read':False,'n_fit_rows':int(tr.sum()),'n_select_rows':int(va.sum()),'n_sequences':len(d['seq'])}
    (HERE/'v1_results.json').write_text(json.dumps(result,indent=2));np.savez(HERE/'v1_predictions.npz',y=y[va],p=p[va],weight=w[va],seq=np.repeat(d['seq'],160)[va],**preds)
    print('FINISHED',json.dumps({k:v for k,v in result.items() if k!='grid'}),flush=True)

if __name__=='__main__':main()
