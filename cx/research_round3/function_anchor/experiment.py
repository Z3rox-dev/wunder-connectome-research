"""Compare frozen-parent logit KL against prediction-MSE anchoring.

Inspired by Learning without Forgetting; this is same-task/domain adaptation,
not a reproduction of the original continual vision benchmark. No teacher
cache, future context, validation-test fitting, or production edits.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):
    os.environ[k]='1'
os.environ['CX_FASTSCAN']='1'
import argparse, hashlib, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
FROZEN=ROOT/'research_round3/confirmation_hold400/common_frozen.py'
COMMON_HASH='59665459a0bc8c1a289f476410036e757d510465538a9f63d75089f46b1901f1'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert sha(FROZEN)==COMMON_HASH
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('common',FROZEN)
common=importlib.util.module_from_spec(spec);sys.modules['common']=common;spec.loader.exec_module(common)
BASE=ROOT/'research_round3/finetune/experiment.py'
spec=importlib.util.spec_from_file_location('matched_ft_control',BASE)
control=importlib.util.module_from_spec(spec);spec.loader.exec_module(control)


def anchor(out,teacher,y,rr,mode):
    if mode=='mse30':
        w=y.abs()*rr[...,None]
        return 30*(w*(out[...,:2].float()-teacher[...,:2].float()).square()).sum()/w.sum().clamp_min(1e-8)
    coef={'kl1':1.,'kl10':10.}[mode];temperature=2.
    logp=F.log_softmax(out[...,2:].float().reshape(*rr.shape,2,15)/temperature,-1)
    q=F.softmax(teacher[...,2:].float().reshape(*rr.shape,2,15)/temperature,-1)
    kl=F.kl_div(logp,q,reduction='none').sum((-1,-2))
    return coef*temperature**2*(rr*kl).sum()/rr.sum().clamp_min(1e-8)


def prepare():
    path=HERE/'protocol.json'
    if path.exists():raise RuntimeError('Protocol already exists; preserve it')
    old=json.loads((control.HERE/'protocol.json').read_text())
    # Gradient checks before any fitting or candidate score reads.
    torch.manual_seed(72103)
    out=torch.randn(2,12,32,requires_grad=True)
    teacher=out.detach().clone();y=torch.randn(2,12,2).clamp(-2,2);rw=torch.rand(2,12);rw[:,0]=0
    checks={}
    for mode in ('kl1','kl10','mse30'):
        loss=anchor(out,teacher,y,rw,mode)
        grad=torch.autograd.grad(loss,out,retain_graph=True)[0]
        checks[mode]={'identical_loss':float(loss.detach()),'identical_grad_max':float(grad.abs().max()),
                      'zero_weight_grad_max':float(grad[:,0].abs().max())}
        assert abs(loss.item())<2e-5 and grad.abs().max()<2e-5 and grad[:,0].abs().max()==0
    sources={str(s):str(ROOT/f'runs/LE8TM_s{s}_last.pt') for s in (700,800)}
    proto={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
           'scientific_source':'https://arxiv.org/abs/1606.09282',
           'novelty':'Existing KD is scalar-output teacher regression. New contrast is same-parent logit distribution KL vs same-parent scalar MSE anchoring, not a claim that KD is new.',
           'fit_indices':old['fit_indices'],'tune_indices':old['tune_indices'],
           'sources':sources,'source_hashes':{k:sha(v) for k,v in sources.items()},
           'common_sha256':COMMON_HASH,'control_sha256':sha(BASE),'experiment_sha256':sha(__file__),
           'arms':['mse30','kl1','kl10'],'temperature':2.,'kl_weighting':'rr=.1+mask, warmup0; sum two target KL times T squared',
           'mse_weighting':'abs(clipped y)*rr, coefficient30; parent from same source, not production ensemble KD',
           'unchanged':'3epochs,fixedepoch3,624fit/312tune,batch8,chunk1000,AdamW2e-4wd.01,OneCycle,CE+batchPearson+.1MSE,decoder fixed',
           'parent_mode':'frozen eval, same causal input/state history, no teacher cache',
           'seeds':{'700':81103,'800':91103},
           'selection':'On parent700 fixedep3: choose best KL coefficient on V1-tune. Advance only if it beats max(mse30, existing head-only, fullFT and L2-SP.01) by .0002. Replicate chosen KL and mse30 on parent800, with no new hyperparameter choice.',
           'V2':'Not loaded in this script. Any V2 extension needs a new frozen checkpoint/selection plan. Previous round3 V2 results were already seen; adaptive research acknowledged.',
           'tests':checks,'rentals':0}
    path.write_text(json.dumps(proto,indent=2)+'\n')
    print('PREPARED',json.dumps(checks),flush=True)


def train(source_seed,mode):
    proto=json.loads((HERE/'protocol.json').read_text())
    assert sha(BASE)==proto['control_sha256'] and sha(__file__)==proto['experiment_sha256']
    source=Path(proto['sources'][str(source_seed)])
    assert sha(source)==proto['source_hashes'][str(source_seed)]
    control.setup();seed=proto['seeds'][str(source_seed)];torch.manual_seed(seed);np.random.seed(seed)
    fit=np.asarray(proto['fit_indices']);tune=np.asarray(proto['tune_indices'])
    work=HERE/f's{source_seed}_{mode}';work.mkdir(exist_ok=False)
    model,ck=control.make_model(source);parent,_=control.make_model(source)
    parent.eval();parent.requires_grad_(False)
    meta={**proto,'source':str(source),'seed':seed,'mode':mode}
    (work/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    X,Y=common.load('valid');M=np.load(ROOT/'data/valid_m.npy',mmap_mode='r')
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,2e-4,total_steps=3*((len(fit)+7)//8)*20,pct_start=.05,final_div_factor=50)
    rng=np.random.default_rng(seed+1);history=[];start=time.perf_counter()
    for ep in range(1,4):
        model.train();order=rng.permutation(fit);total=0.;anc=0.;count=0
        for bi,lo in enumerate(range(0,len(fit),8)):
            ix=order[lo:lo+8];x=torch.from_numpy(np.asarray(X[ix],np.float32)).cuda()
            y=torch.from_numpy(np.asarray(Y[ix],np.float32)).cuda().clamp(-2,2)
            rw=torch.from_numpy(np.asarray(M[ix],np.float32)).cuda()+.1;rw[:,:99]=0
            st=None;pst=None
            for t in range(0,20000,1000):
                opt.zero_grad(set_to_none=True)
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                    teacher,pst=parent(x[:,t:t+1000],pst)
                with torch.autocast('cuda',dtype=torch.bfloat16):out,st=model(x[:,t:t+1000],st)
                st=common.detach(st);yy=y[:,t:t+1000];rr=rw[:,t:t+1000]
                extra=anchor(out,teacher,yy,rr,mode)
                loss=control.data_loss(out,yy,rr)+extra
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step();sched.step();total+=loss.item();anc+=extra.item();count+=1
            if bi%24==0:print(json.dumps({'source':source_seed,'mode':mode,'epoch':ep,'batch':bi,'loss':total/count,'anchor':anc/count,'seconds':time.perf_counter()-start}),flush=True)
        stats=control.evaluate(model,tune,X,Y,M);scores=control.score_moments(stats)
        record={'epoch':ep,'score':scores.tolist(),'mean':float(scores.mean()),'seconds':time.perf_counter()-start}
        history.append(record)
        assert all(p.grad is None for p in parent.parameters())
        assert all(torch.equal(v.detach().cpu(),ck['sd'][k]) for k,v in parent.state_dict().items())
        torch.save({'cfg':ck['cfg'],'dscale':ck['dscale'],'sd':model.state_dict(),'history':history,'manifest':meta},work/f'epoch{ep}.pt')
        np.save(work/f'epoch{ep}_v1_moments.npy',stats)
        (work/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print('COMPLETED',json.dumps(record),flush=True)
    selection={'epoch':3,'source':str(work/'epoch3.pt'),'mean':history[-1]['mean'],'fixed_before_training':True,
               'peak_bytes':torch.cuda.max_memory_allocated(),'parent_unchanged':True}
    (work/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','train'])
    ap.add_argument('--source-seed',type=int,choices=[700,800],default=700)
    ap.add_argument('--mode',choices=['mse30','kl1','kl10']);a=ap.parse_args()
    if a.action=='prepare':prepare()
    else:
        if a.mode is None:ap.error('--mode is required for train')
        train(a.source_seed,a.mode)
