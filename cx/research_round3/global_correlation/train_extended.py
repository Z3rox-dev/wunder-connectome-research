"""Controlled full-network weighted B2P-inspired fine-tuning.

Shares the independently executed lambda=0 finetune control exactly. Only
the Pearson component changes. Full fitting-population moments initialize
and refresh each epoch, EMA tracks intervening SGD updates. No V2 reads.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):os.environ[k]='1'
os.environ['CX_FASTSCAN']='1'
import argparse,json,time,sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'finetune'))
import experiment as control
from common import load,detach,wcorr_loss
from global_loss import MomentSketch,raw_moments


@torch.no_grad()
def exact_refresh(model,ids,X,Y,M):
    model.eval(); total=torch.zeros((2,6),device='cuda',dtype=torch.float64);n=0
    for a in range(0,len(ids),8):
        ix=ids[a:a+8];x=torch.from_numpy(np.asarray(X[ix],np.float32)).cuda()
        y=torch.from_numpy(np.asarray(Y[ix],np.float32)).cuda().clamp(-2,2)
        rr=torch.from_numpy(np.asarray(M[ix],np.float32)).cuda()+.1;rr[:,:99]=0
        state=None
        for t in range(0,20000,1000):
            with torch.autocast('cuda',dtype=torch.bfloat16):out,state=model(x[:,t:t+1000],state)
            yy=y[:,t:t+1000].reshape(-1,2);w=yy.abs()*rr[:,t:t+1000].reshape(-1,1)
            p=out[...,:2].float().reshape(-1,2)
            total+=raw_moments(p,yy,w);n+=len(p)
    return total/n


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--alpha',type=float,choices=[.001,.01],required=True)
    ap.add_argument('--seed',type=int,default=91103)
    ap.add_argument('--source',type=Path,default=Path('/workspace/cx/runs/LE8TM_s800_last.pt'))
    ap.add_argument('--anchor',type=float,default=0.)
    ap.add_argument('--all-v1',action='store_true');args=ap.parse_args()
    control.setup();torch.manual_seed(args.seed);np.random.seed(args.seed)
    source_protocol=json.loads((HERE.parent/'finetune/protocol.json').read_text())
    assert args.source.is_file()
    fit=np.asarray(source_protocol['fit_indices']);tune=np.asarray(source_protocol['tune_indices'])
    if args.all_v1: fit=np.sort(np.concatenate((fit,tune)))
    work=HERE/f'alpha_{args.alpha:g}_anchor{args.anchor:g}_s{args.seed}_{args.source.stem}'
    if args.all_v1:work=work.with_name(work.name+'_allv1')
    work.mkdir(exist_ok=True)
    if (work/'selection.json').exists():raise RuntimeError('Completed experiment already exists')
    protocol={**source_protocol,'source_checkpoint':str(args.source),'source_sha256':control.sha(args.source),
        'source_log':str(Path('/workspace/cx/logs')/(args.source.stem.replace('_last','')+'.log')),
        'fit_indices':fit.tolist(),'all_v1_refit':args.all_v1,'anchor':args.anchor,
        'checkpoint_selection':'epoch3 FIXED from first-stage V1 choice; subsequent V1 is diagnostic only','method':'weighted B2P-inspired raw-moment EMA with full-fit refresh each epoch',
        'alpha_grid':[.001,.01],'alpha':args.alpha,'seed':args.seed,
        'loss_change':'Replace ONLY batch Pearson by detached global-moment pseudo-loss; CE/MSE identical',
        'coefficient_caveat':'Exact global derivative for correct current moments; stale EMA during SGD is approximate',
        'source_reference':'https://arxiv.org/abs/2610.38171',
        'source_hashes':{str(p):control.sha(p) for p in [Path(__file__),HERE/'global_loss.py',HERE.parent/'finetune/experiment.py',Path('/workspace/cx/common.py')]}}
    (work/'manifest.json').write_text(json.dumps(protocol,indent=2)+'\n')
    X,Y=load('valid');M=np.load('/workspace/cx/data/valid_m.npy',mmap_mode='r')
    model,ck=control.make_model(args.source);steps=3*((len(fit)+7)//8)*20
    reference={n:p.detach().clone() for n,p in model.named_parameters() if not n.startswith('head.')}
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,2e-4,total_steps=steps,pct_start=.05,final_div_factor=50)
    start=time.time();base=HERE/('baseline_'+control.sha(args.source)[:16]+'_v1_moments.npy')
    st=np.load(base) if base.exists() else control.evaluate(model,tune,X,Y,M)
    if not base.exists(): np.save(base,st)
    ss=control.score_moments(st);history=[{'epoch':0,'score':ss.tolist(),'mean':float(ss.mean())}]
    best=float(ss.mean());selected={'epoch':0,'source':str(args.source),'mean':best}
    rng=np.random.default_rng(args.seed+1)
    for ep in range(1,4):
        meanraw=exact_refresh(model,fit,X,Y,M)
        np.save(work/f'epoch{ep}_initial_moments.npy',meanraw.cpu().numpy())
        sketch=MomentSketch(meanraw,args.alpha)
        print(json.dumps({'alpha':args.alpha,'epoch':ep,'exact_refresh_complete':True,'seconds':time.time()-start}),flush=True)
        model.train();order=rng.permutation(fit);ls=0.;nl=0
        for b,a in enumerate(range(0,len(order),8)):
            ix=order[a:a+8];x=torch.from_numpy(np.asarray(X[ix],np.float32)).cuda()
            y=torch.from_numpy(np.asarray(Y[ix],np.float32)).cuda().clamp(-2,2)
            rr=torch.from_numpy(np.asarray(M[ix],np.float32)).cuda()+.1;rr[:,:99]=0
            state=None
            for t in range(0,20000,1000):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):out,state=model(x[:,t:t+1000],state)
                state=detach(state);yy=y[:,t:t+1000];rw=rr[:,t:t+1000]
                p=out[...,:2].float().reshape(-1,2);yf=yy.reshape(-1,2);wf=yf.abs()*rw.reshape(-1,1)
                loss=control.data_loss(out,yy,rw)-wcorr_loss(p,yf,wf)+sketch.loss(p,yf,wf)
                if args.anchor:loss=loss+.5*args.anchor*sum((p-reference[n]).square().sum() for n,p in model.named_parameters() if n in reference)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                sketch.update(p,yf,wf)
                opt.step();sched.step();ls+=float(loss.detach());nl+=1
            if b%16==0:print(json.dumps({'alpha':args.alpha,'epoch':ep,'batch':b,'pseudo_loss':ls/nl,'seconds':time.time()-start}),flush=True)
        st=control.evaluate(model,tune,X,Y,M);ss=control.score_moments(st)
        entry={'epoch':ep,'score':ss.tolist(),'mean':float(ss.mean()),'seconds':time.time()-start}
        history.append(entry)
        torch.save({'cfg':ck['cfg'],'dscale':ck['dscale'],'sd':model.state_dict(),'history':history,'manifest':protocol},work/f'epoch{ep}.pt')
        np.save(work/f'epoch{ep}_v1_moments.npy',st)
        if ep==3:selected={'epoch':3,'source':str(work/'epoch3.pt'),'mean':entry['mean'],'fixed_without_second_stage_selection':True}
        (work/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print(json.dumps({'completed':entry,'alpha':args.alpha}),flush=True)
    (work/'selection.json').write_text(json.dumps(selected,indent=2)+'\n')
    print(json.dumps({'done':args.alpha,'selection':selected,'seconds':time.time()-start,'peak_bytes':torch.cuda.max_memory_allocated()}),flush=True)


if __name__=='__main__':main()
