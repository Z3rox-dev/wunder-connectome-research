"""Matched head-only fine-tuning control; frozen body, same data/loss/schedule."""
import argparse
import ast
import json
import time
from pathlib import Path
import numpy as np
import torch
from experiment import (HERE,SOURCE,BS,CHUNK,EPOCHS,Net,load,detach,sha,
                        data_loss,evaluate,score_moments,splits,setup)


def provenance(path):
    log=Path('/workspace/cx/logs')/(path.stem.removesuffix('_last')+'.log')
    line=next(s for s in log.read_text().splitlines() if s.startswith('Namespace('))
    expr=ast.parse(line[:line.rfind(')')+1],mode='eval').body
    args={k.arg:ast.literal_eval(k.value) for k in expr.keywords}
    for k,v in {'kd':0.,'vrep':0,'validonly':'','init':'','look':'','subset':''}.items():
        assert args[k]==v,(k,args[k],v)
    return {'log':str(log),'log_sha256':sha(log),'train_only_fields':{k:args[k] for k in ['kd','vrep','validonly','init','look','subset','nseq']},
            'note':'fixed _last; vrep0 means nominal addvalid=v1 adds no Valid rows; decoder/Unmix/mask auxiliaries retained'}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,required=True);ap.add_argument('--lam',type=float,default=0.,choices=[0.])
    ap.add_argument('--seed',type=int,default=91103);ap.add_argument('--full-v1',action='store_true')
    args=ap.parse_args();setup();torch.manual_seed(args.seed);np.random.seed(args.seed)
    original=json.loads((HERE/'protocol.json').read_text())
    parent=HERE/(('refit_headonly_' if args.full_v1 else 'headonly_')+args.source.stem.removesuffix('_last'))
    parent.mkdir(exist_ok=True)
    work=parent/f'lambda_{args.lam:g}_s{args.seed}';work.mkdir(exist_ok=True)
    if (work/'selection.json').exists():raise RuntimeError('Finished run exists; preserve artifacts')
    fit=np.asarray(splits()['v1'] if args.full_v1 else original['fit_indices'])
    tune=np.asarray(original['tune_indices'])
    meta={**original,'source_checkpoint':str(args.source),'source_sha256':sha(args.source),
          'source_provenance':provenance(args.source),'seed':args.seed,'lambda':args.lam,
          'fit_indices':fit.tolist(),'tune_indices':tune.tolist(),'full_v1_refit':args.full_v1,
          'selection':'fixed epoch3, no checkpoint or lambda selection in this replication',
          'source_hashes':{str(f):sha(f) for f in [Path(__file__),HERE/'experiment.py',Path('/workspace/cx/common.py')]}}
    meta['source_log']=meta['source_provenance']['log'];meta['head_only']=True
    (work/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    X,Y=load('valid');M=np.load('/workspace/cx/data/valid_m.npy',mmap_mode='r')
    ck=torch.load(args.source,map_location='cpu',weights_only=False)
    model=Net(ck['dscale'],**ck['cfg']).cuda();model.load_state_dict(ck['sd'])
    for n,p in model.named_parameters(): p.requires_grad_(n.startswith('head.'))
    meta['trainable_parameter_names']=[n for n,p in model.named_parameters() if p.requires_grad]
    (work/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    reference={n:p.detach().clone() for n,p in model.named_parameters() if not n.startswith('head.')}
    body=[(n,p) for n,p in model.named_parameters() if n in reference]
    steps=EPOCHS*((len(fit)+BS-1)//BS)*(20000//CHUNK)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,2e-4,total_steps=steps,pct_start=.05,final_div_factor=50)
    start=time.time();history=[]
    # A separate baseline namespace prevents reuse of the s700 baseline on s800.
    baseline=parent/'baseline_v1_moments.npy';base_meta=parent/'baseline_source.json'
    if baseline.exists():
        assert json.loads(base_meta.read_text())['source_sha256']==sha(args.source)
        stats=np.load(baseline)
    else:
        stats=evaluate(model,tune,X,Y,M);np.save(baseline,stats)
        base_meta.write_text(json.dumps({'source_sha256':sha(args.source),'tune_indices':tune.tolist()},indent=2)+'\n')
    ss=score_moments(stats);history.append({'epoch':0,'score':ss.tolist(),'mean':float(ss.mean()),'seconds':time.time()-start,'anchor_squared':0.})
    order_rng=np.random.default_rng(args.seed+1)
    for ep in range(1,EPOCHS+1):
        model.train();order=order_rng.permutation(fit);loss_sum=0.;nloss=0
        for b,a in enumerate(range(0,len(order),BS)):
            ix=order[a:a+BS]
            x=torch.from_numpy(np.asarray(X[ix],np.float32)).cuda()
            y=torch.from_numpy(np.asarray(Y[ix],np.float32)).cuda().clamp(-2,2)
            rw=torch.from_numpy(np.asarray(M[ix],np.float32)).cuda()+.1;rw[:,:99]=0
            state=None
            for t in range(0,20000,CHUNK):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):out,state=model(x[:,t:t+CHUNK],state)
                state=detach(state);loss=data_loss(out,y[:,t:t+CHUNK],rw[:,t:t+CHUNK])
                if args.lam:loss=loss+.5*args.lam*sum((p-reference[n]).square().sum() for n,p in body)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step();sched.step();loss_sum+=float(loss.detach());nloss+=1
            if b%16==0:print(json.dumps({'lambda':args.lam,'source':args.source.name,'epoch':ep,'batch':b,'loss':loss_sum/nloss,'seconds':time.time()-start}),flush=True)
        stats=evaluate(model,tune,X,Y,M);ss=score_moments(stats)
        with torch.no_grad():anchor=float(sum((p-reference[n]).square().sum() for n,p in body))
        item={'epoch':ep,'score':ss.tolist(),'mean':float(ss.mean()),'seconds':time.time()-start,'anchor_squared':anchor}
        history.append(item)
        saved={'cfg':ck['cfg'],'dscale':ck['dscale'],'sd':model.state_dict(),'history':history,'manifest':meta}
        torch.save(saved,work/f'epoch{ep}.pt');np.save(work/f'epoch{ep}_v1_moments.npy',stats)
        (work/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print(json.dumps({'completed':item,'lambda':args.lam,'source':args.source.name}),flush=True)
    chosen={'epoch':EPOCHS,'source':str(work/f'epoch{EPOCHS}.pt'),'mean':history[-1]['mean'],'fixed_before_replication':True}
    (work/'selection.json').write_text(json.dumps(chosen,indent=2)+'\n')
    print(json.dumps({'done':args.lam,'source':args.source.name,'selection':chosen,'seconds':time.time()-start,'peak_bytes':torch.cuda.max_memory_allocated()}),flush=True)


if __name__=='__main__':main()
