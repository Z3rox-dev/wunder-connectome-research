"""Prespecified transfer of the recipe to existing causal STETT students.

Compare labels-only full fine-tuning to labels-only B2P + body anchor.
This is NOT a comparison against the production KD30 fine-tuning recipe.
Training starts only on an explicit coordinator command after parent V2.
"""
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
from experiment import (HERE,sha,splits,setup,Net,load,detach,data_loss,
                        evaluate,score_moments,wcorr_loss)

GLOBAL=HERE.parent/'global_correlation'
sys.path.insert(0,str(GLOBAL))
from global_loss import MomentSketch
from train_extended import exact_refresh


def prepare():
    provenance=json.loads((HERE/'student_provenance.json').read_text())
    p={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
       'stage':'prespecified before clean-parent V2; no student training yet',
       'source_provenance':str(HERE/'student_provenance.json'),
       'source_provenance_sha256':sha(HERE/'student_provenance.json'),
       'sources':{k:{'checkpoint':v['checkpoint'],'checkpoint_sha256':v['checkpoint_sha256']}
                  for k,v in provenance['students'].items()},
       'finetune_seeds':{'96':81103,'197':91103},
       'fit_indices':splits()['v1'].tolist(),
       'diagnostic_indices':json.loads((HERE/'protocol.json').read_text())['tune_indices'],
       'modes':['fullft','combined'], 'alpha':.001, 'anchor':.01,
       'epochs':3,'batch_size':8,'chunk_length':1000,'warmup_zero_weight':99,
       'loss':'Same labels-only Pearson+.1MSE+sum2CE as first-stage control; trueMask+.1, targets±2. Combined replaces batch Pearson only with frozen global-moment pseudo-loss and adds anchor.',
       'optimizer':'AdamW lr2e-4 wd.01 fused; OneCycle max2e-4,pct_start.05,final_div50; gradclip1',
       'new_KD':False,'decoder_moments':'fixed from each source',
       'checkpoint_selection':'epoch3 fixed, no V1 or V2 selection of checkpoint/hyperparameters',
       'v1_score_role':'in-sample diagnostic only; source teacher best-checkpoint selection already involved V1 historically',
       'v2_policy':'single evaluation of frozen student pairs after training; no V2 reads in this trainer',
       'comparison_scope':'labels-only fullFT versus labels-only combined; not production KD30 F-step',
       'hold400_policy':'do not call it held out: source students trained on allTrain including these400',
       'source_hashes':{str(f):sha(f) for f in [Path(__file__),HERE/'experiment.py',GLOBAL/'global_loss.py',GLOBAL/'train_extended.py',Path('/workspace/cx/common.py')]}}
    path=HERE/'student_transfer_protocol.json'
    if path.exists():raise RuntimeError('Preserve existing prespecified protocol')
    path.write_text(json.dumps(p,indent=2)+'\n')
    return p


def train(source_seed,mode):
    protocol=json.loads((HERE/'student_transfer_protocol.json').read_text())
    for p,h in protocol['source_hashes'].items():
        actual=FROZEN_COMMON if p=='/workspace/cx/common.py' else p
        assert sha(actual)==h,('source changed after preregistration',p,str(actual))
    source_spec=protocol['sources'][str(source_seed)];source=Path(source_spec['checkpoint'])
    assert sha(source)==source_spec['checkpoint_sha256']
    seed=protocol['finetune_seeds'][str(source_seed)]
    setup();torch.manual_seed(seed);np.random.seed(seed)
    fit=np.asarray(protocol['fit_indices']);diag=np.asarray(protocol['diagnostic_indices'])
    assert set(fit)==set(splits()['v1']) and not set(fit)&set(splits()['v2'])
    parent=HERE/'student_transfer'/f'STETT_s{source_seed}';parent.mkdir(parents=True,exist_ok=True)
    work=parent/mode;work.mkdir(exist_ok=True)
    if (work/'selection.json').exists():raise RuntimeError('Completed run exists')
    alpha=protocol['alpha'];anchor=protocol['anchor'] if mode=='combined' else 0.
    meta={**protocol,'mode':mode,'source_checkpoint':str(source),'source_sha256':sha(source),
          'source_seed':source_seed,'seed':seed,'active_anchor':anchor,
          'protocol_sha256':sha(HERE/'student_transfer_protocol.json')}
    meta['runtime_source_map']={'/workspace/cx/common.py':str(FROZEN_COMMON),'student_transfer.py':str(Path(__file__))}
    meta['runtime_source_hashes']={str(FROZEN_COMMON):sha(FROZEN_COMMON),str(Path(__file__)):sha(Path(__file__))}
    meta['runtime_migration_manifest_sha256']=sha(HERE/'student_runtime_migration.json')
    (work/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    X,Y=load('valid');M=np.load('/workspace/cx/data/valid_m.npy',mmap_mode='r')
    ck=torch.load(source,map_location='cpu',weights_only=False)
    model=Net(ck['dscale'],**ck['cfg']).cuda();model.load_state_dict(ck['sd'])
    reference={n:p.detach().clone() for n,p in model.named_parameters() if not n.startswith('head.')}
    steps=3*((len(fit)+7)//8)*20
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,2e-4,total_steps=steps,pct_start=.05,final_div_factor=50)
    start=time.time();history=[]
    baseline=parent/'baseline_diagnostic_moments.npy'
    if baseline.exists():st=np.load(baseline)
    else:st=evaluate(model,diag,X,Y,M);np.save(baseline,st)
    ss=score_moments(st);history.append({'epoch':0,'diagnostic_score':ss.tolist(),'mean':float(ss.mean()),'seconds':time.time()-start})
    rng=np.random.default_rng(seed+1)
    for ep in range(1,4):
        if mode=='combined':
            raw=exact_refresh(model,fit,X,Y,M);sketch=MomentSketch(raw,alpha)
            np.save(work/f'epoch{ep}_initial_moments.npy',raw.cpu().numpy())
        model.train();order=rng.permutation(fit);ls=0.;nl=0
        for b,a in enumerate(range(0,len(order),8)):
            ix=order[a:a+8];x=torch.from_numpy(np.asarray(X[ix],np.float32)).cuda()
            y=torch.from_numpy(np.asarray(Y[ix],np.float32)).cuda().clamp(-2,2)
            rr=torch.from_numpy(np.asarray(M[ix],np.float32)).cuda()+.1;rr[:,:99]=0;state=None
            for t in range(0,20000,1000):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):out,state=model(x[:,t:t+1000],state)
                state=detach(state);yy=y[:,t:t+1000];rw=rr[:,t:t+1000]
                loss=data_loss(out,yy,rw)
                if mode=='combined':
                    pred=out[...,:2].float().reshape(-1,2);yf=yy.reshape(-1,2);wf=yf.abs()*rw.reshape(-1,1)
                    loss=loss-wcorr_loss(pred,yf,wf)+sketch.loss(pred,yf,wf)
                    loss=loss+.5*anchor*sum((p-reference[n]).square().sum() for n,p in model.named_parameters() if n in reference)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if mode=='combined':sketch.update(pred,yf,wf)
                opt.step();sched.step();ls+=float(loss.detach());nl+=1
            if b%24==0:print(json.dumps({'source_seed':source_seed,'mode':mode,'epoch':ep,'batch':b,'loss':ls/nl,'seconds':time.time()-start}),flush=True)
        st=evaluate(model,diag,X,Y,M);ss=score_moments(st)
        item={'epoch':ep,'diagnostic_score':ss.tolist(),'mean':float(ss.mean()),'seconds':time.time()-start,'score_is_in_sample':True}
        history.append(item)
        torch.save({'cfg':ck['cfg'],'dscale':ck['dscale'],'sd':model.state_dict(),'history':history,'manifest':meta},work/f'epoch{ep}.pt')
        np.save(work/f'epoch{ep}_diagnostic_moments.npy',st)
        (work/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print(json.dumps({'completed':item,'source_seed':source_seed,'mode':mode}),flush=True)
    chosen={'epoch':3,'source':str(work/'epoch3.pt'),'fixed_before_training':True,'source_sha256':sha(work/'epoch3.pt')}
    (work/'selection.json').write_text(json.dumps(chosen,indent=2)+'\n')
    print(json.dumps({'done':mode,'source_seed':source_seed,'selected':chosen,'seconds':time.time()-start,'peak_bytes':torch.cuda.max_memory_allocated()}),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','train'])
    ap.add_argument('--source-seed',type=int,choices=[96,197]);ap.add_argument('--mode',choices=['fullft','combined'])
    a=ap.parse_args()
    if a.phase=='prepare':
        p=prepare();print(json.dumps({'created_utc':p['created_utc'],'modes':p['modes'],'alpha':p['alpha'],'anchor':p['anchor'],'epochs':p['epochs'],'fit_count':len(p['fit_indices'])}))
    else:
        if a.source_seed is None or a.mode is None:ap.error('train requires --source-seed and --mode')
        train(a.source_seed,a.mode)
