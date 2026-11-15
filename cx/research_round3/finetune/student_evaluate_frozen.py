"""One fixed V2 transfer endpoint; actual pair predictions, no model selection."""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
# Operational migration only: load the exact preregistered common source.
import os as _os
import hashlib as _hashlib
import importlib.util as _importlib_util
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):
    _os.environ[_name]='1'
_os.environ['CX_FASTSCAN']='1'
FROZEN_COMMON=Path(__file__).resolve().parent/'recovered_common.py'
assert _hashlib.sha256(FROZEN_COMMON.read_bytes()).hexdigest()=='59665459a0bc8c1a289f476410036e757d510465538a9f63d75089f46b1901f1'
sys.path.insert(0,'/workspace/cx')
_spec=_importlib_util.spec_from_file_location('common',FROZEN_COMMON)
_common=_importlib_util.module_from_spec(_spec)
sys.modules['common']=_common
_spec.loader.exec_module(_common)
CANONICAL_EVALUATOR=Path(__file__).resolve().parent/'student_evaluate.py'
from experiment import HERE,sha,splits,Net,load,moments,score_moments,setup

OUT=HERE/'student_transfer'


def plan():
    OUT.mkdir(exist_ok=True)
    cfg={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'training_protocol':str(HERE/'student_transfer_protocol.json'),
         'training_protocol_sha256':sha(HERE/'student_transfer_protocol.json'),
         'source_seeds':[96,197],'models':['original','fullft','combined'],
         'pair_weights':[.5,.5], 'primary':'combined_pair minus fullft_pair',
         'secondary':['combined_pair minus original_pair','fullft_pair minus original_pair'],
         'epochs':3,'selection':'none; all methods and epoch fixed in training protocol',
         'metric':'Global clipped y/p±2, abs(clipped y), true valid_m after99 warmup, mean2targets',
         'bootstrap_count':3000,'bootstrap_seed':112103,
         'regime_diagnostics':'causal classifier from first99 feature rows, never target labels or routing',
         'conditioning':'Additional transfer endpoint, execution triggered by positive but inconclusive clean-parent V2; CIs descriptive, not pristine independent confirmation',
         'no_train_hold400':'Both original STETT students saw all Train, including hold400',
         'script_sha256':sha(CANONICAL_EVALUATOR)}
    path=OUT/'evaluation_plan.json'
    if path.exists():raise RuntimeError('Preserve existing evaluation plan')
    path.write_text(json.dumps(cfg,indent=2)+'\n')
    return cfg


def lock():
    p=json.loads((OUT/'evaluation_plan.json').read_text())
    assert p['script_sha256']==sha(CANONICAL_EVALUATOR)
    tp=json.loads(Path(p['training_protocol']).read_text())
    assert sha(p['training_protocol'])==p['training_protocol_sha256']
    models={}
    for seed in p['source_seeds']:
        source=Path(tp['sources'][str(seed)]['checkpoint'])
        original=torch.load(source,map_location='cpu',weights_only=False)
        assert sha(source)==tp['sources'][str(seed)]['checkpoint_sha256']
        models[f'original_{seed}']={'path':str(source),'sha256':sha(source)}
        for mode in ['fullft','combined']:
            path=OUT/f'STETT_s{seed}'/mode/'epoch3.pt'
            selection=path.parent/'selection.json';assert selection.exists()
            ck=torch.load(path,map_location='cpu',weights_only=False);m=ck['manifest']
            assert m['mode']==mode and m['source_seed']==seed
            assert m['source_sha256']==sha(source)
            assert m['protocol_sha256']==p['training_protocol_sha256']
            assert set(m['fit_indices'])==set(splits()['v1']) and not set(m['fit_indices'])&set(splits()['v2'])
            assert len(ck['history'])==4 and ck['cfg']==original['cfg']
            assert torch.equal(ck['sd']['m1'],original['sd']['m1']) and torch.equal(ck['sd']['m0'],original['sd']['m0'])
            assert all(torch.isfinite(v).all() for v in ck['sd'].values())
            assert m['new_KD'] is False and m['active_anchor']==(.01 if mode=='combined' else 0.)
            models[f'{mode}_{seed}']={'path':str(path),'sha256':sha(path)}
    classifier=Path('/workspace/cx/runs/regime_clf.npz')
    frozen={**p,'locked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'models_frozen':models,'classifier':str(classifier),'classifier_sha256':sha(classifier),
            'common_sha256':sha(FROZEN_COMMON),'common_path':str(FROZEN_COMMON),
            'evaluator_runtime_path':str(Path(__file__)),'evaluator_runtime_sha256':sha(Path(__file__)),
            'runtime_migration_manifest_sha256':sha(HERE/'student_runtime_migration.json')}
    path=OUT/'evaluation_lock.json'
    if path.exists():
        old=json.loads(path.read_text());assert old['models_frozen']==models
        return old
    path.write_text(json.dumps(frozen,indent=2)+'\n')
    return frozen


def evaluate():
    path=OUT/'evaluation_lock.json';assert path.exists()
    if (OUT/'v2_results.json').exists():raise RuntimeError('Completed fixed V2 evaluation already exists')
    frozen=json.loads(path.read_text());locksha=sha(path)
    assert frozen['script_sha256']==sha(CANONICAL_EVALUATOR)
    assert frozen['common_sha256']==sha(FROZEN_COMMON)
    assert frozen['evaluator_runtime_sha256']==sha(Path(__file__))
    assert frozen['runtime_migration_manifest_sha256']==sha(HERE/'student_runtime_migration.json')
    assert frozen['classifier_sha256']==sha(frozen['classifier'])
    setup();models={}
    for name,rec in frozen['models_frozen'].items():
        assert sha(rec['path'])==rec['sha256']
        ck=torch.load(rec['path'],map_location='cpu',weights_only=False)
        model=Net(ck['dscale'],**ck['cfg']).cuda().eval();model.load_state_dict(ck['sd'])
        models[name]=model
    X,Y=load('valid');M=np.load('/workspace/cx/data/valid_m.npy',mmap_mode='r')
    ids=splits()['v2'];clf=np.load(frozen['classifier']);stats={};regs=[];scored=0;start=time.time()
    with torch.inference_mode():
        for a in range(0,len(ids),4):
            ix=ids[a:a+4];xn=np.asarray(X[ix],np.float32);xx=torch.from_numpy(xn).cuda()
            pp={}
            for name,model in models.items():
                state=None;parts=[]
                for t in range(0,20000,1000):
                    with torch.autocast('cuda',dtype=torch.bfloat16):out,state=model(xx[:,t:t+1000],state)
                    parts.append(out[...,:2].float().cpu().numpy())
                pred=np.concatenate(parts,axis=1);assert np.isfinite(pred).all();pp[name]=pred
            for mode in frozen['models']:
                pp[mode+'_pair']=.5*(pp[f'{mode}_96']+pp[f'{mode}_197'])
            yy=np.asarray(Y[ix],np.float32);mm=np.array(M[ix]);mm[:,:99]=False;scored+=int(mm.sum())
            for name,pred in pp.items():stats.setdefault(name,[]).append(moments(yy,pred,mm))
            for row in xn:
                w=row[:99];dw=np.abs(np.diff(w,axis=0))
                f=np.r_[w.mean(0),w.std(0),dw.mean(0),(dw>1e-6).mean(0)]
                regs.append(int(np.argmax(((f-clf['mu'])/clf['sd'])@clf['coef'].T+clf['b'])))
            if a%128==0:print(json.dumps({'v2_sequences_complete':a+len(ix),'seconds':time.time()-start}),flush=True)
    stats={k:np.concatenate(v) for k,v in stats.items()};reg=np.asarray(regs)
    score={k:{'targets':score_moments(v).tolist(),'mean':float(score_moments(v).mean())} for k,v in stats.items()}
    comparisons={};rng=np.random.default_rng(frozen['bootstrap_seed'])
    pairs=[('combined_pair','fullft_pair'),('combined_pair','original_pair'),('fullft_pair','original_pair')]
    samples={a+'__minus__'+b:[] for a,b in pairs}
    for _ in range(frozen['bootstrap_count']):
        ix=rng.integers(0,len(ids),len(ids))
        bs={k:float(score_moments(stats[k][ix]).mean()) for k in ['combined_pair','fullft_pair','original_pair']}
        for a,b in pairs:samples[a+'__minus__'+b].append(bs[a]-bs[b])
    for a,b in pairs:
        key=a+'__minus__'+b
        comparisons[key]={'delta':score[a]['mean']-score[b]['mean'],
                          'paired_sequence_ci95':np.quantile(samples[key],[.025,.975]).tolist()}
    result={'evaluation_lock_sha256':locksha,'sequences':len(ids),'scored_rows':scored,
            'scores':score,'comparisons':comparisons,
            'by_regime':{str(r):{'sequences':int((reg==r).sum()),'scores':{k:float(score_moments(v[reg==r]).mean()) for k,v in stats.items()}} for r in range(4)},
            'metric':frozen['metric'],'conditioning':frozen['conditioning'],
            'comparison_scope':'Labels-only fullFT versus labels-only combined; no claim versus production KD30 F-step',
            'runtime_seconds':time.time()-start,'peak_bytes':torch.cuda.max_memory_allocated()}
    assert sha(path)==locksha
    for rec in frozen['models_frozen'].values():assert sha(rec['path'])==rec['sha256']
    np.savez(OUT/'v2_moments.npz',ids=ids,regime=reg,**stats)
    (OUT/'v2_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['plan','lock','evaluate']);a=ap.parse_args()
    if a.phase=='plan':print(json.dumps(plan(),indent=2))
    elif a.phase=='lock':print(json.dumps(lock(),indent=2))
    else:evaluate()
