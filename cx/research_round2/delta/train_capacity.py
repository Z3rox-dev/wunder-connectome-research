"""Controlled from-scratch minGRU versus gated-delta pilot, isolated artifacts.

Same selected Train sequences, batches, front-end, head, losses and schedule.
Only V1 is read for checkpoint selection; V2 is not evaluated by this program.
No pseudo-label teacher. A reduced-data screen is not a final architecture verdict.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):
    os.environ[name]='1'
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from capacity_model import build, torch, F, HERE
from common import load, splits, detach, EDGES, wcorr_loss, wcorr_np


def moments(y,p,m):
    y=np.clip(y,-2,2).astype(np.float64);p=np.clip(p,-2,2).astype(np.float64)
    w=np.abs(y)*m[...,None]
    return np.stack([w.sum(1),(w*y).sum(1),(w*p).sum(1),(w*y*y).sum(1),
                     (w*p*p).sum(1),(w*y*p).sum(1)],-1)


def score_moments(stats):
    w,sy,sp,syy,spp,syp=stats.sum(0).T
    cov=syp-sy*sp/w
    return cov/np.sqrt(np.maximum(syy-sy*sy/w,1e-30)*np.maximum(spp-sp*sp/w,1e-30))


@torch.no_grad()
def evaluate(model,x,y,m,ids,bs=8):
    model.eval(); allstats=[]
    for a in range(0,len(ids),bs):
        ix=ids[a:a+bs]; xx=torch.from_numpy(np.asarray(x[ix],np.float32)).cuda()
        pp=[]; state=None
        for t in range(0,20000,1000):
            with torch.autocast('cuda',dtype=torch.bfloat16): out,state=model(xx[:,t:t+1000],state)
            pp.append(out[...,:2].float().cpu().numpy())
        pred=np.concatenate(pp,axis=1)
        mask=np.array(m[ix]);mask[:,:99]=False
        allstats.append(moments(np.asarray(y[ix]),pred,mask))
    ss=np.concatenate(allstats)
    return score_moments(ss).tolist(),ss


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['mingru256'],required=True)
    ap.add_argument('--nseq',type=int,default=1024);ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--seed',type=int,default=61103);ap.add_argument('--bs',type=int,default=8)
    ap.add_argument('--v1-count',type=int,default=192);args=ap.parse_args()
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.22)
    np.random.seed(args.seed);torch.manual_seed(args.seed)
    X,Y=load('train');VX,VY=load('valid')
    PM=np.load('/workspace/cx/data/train_pm.npy',mmap_mode='r')
    VM=np.load('/workspace/cx/data/valid_m.npy',mmap_mode='r')
    sp=splits();rng=np.random.default_rng(args.seed)
    fit=np.sort(rng.choice(sp['fit'],args.nseq,replace=False))
    val=np.sort(rng.choice(sp['v1'],min(args.v1_count,len(sp['v1'])),replace=False))
    work=HERE/f'{args.kind}_n{args.nseq}_s{args.seed}';work.mkdir(exist_ok=True)
    ds=1/np.maximum(np.diff(np.asarray(X[fit[:64]],np.float32),axis=1).reshape(-1,112).std(0),1e-3)
    model=build(args.kind,ds,args.seed).cuda()
    edges=torch.tensor(EDGES,device='cuda')
    bins=np.asarray(Y[fit[:min(400,len(fit))],99:]).reshape(-1,2).clip(-2,2)
    with torch.no_grad():
        for k in range(2):
            bi=np.searchsorted(EDGES,bins[:,k],side='left');count=np.bincount(bi,minlength=15).clip(1)
            m1=np.bincount(bi,weights=np.abs(bins[:,k])*bins[:,k],minlength=15)/count
            m0=np.bincount(bi,weights=np.abs(bins[:,k]),minlength=15)/count
            model.m1[k].copy_(torch.tensor(m1,device='cuda'));model.m0[k].copy_(torch.tensor(m0,device='cuda'))
    del bins
    params=sum(p.numel() for p in model.parameters())
    steps=args.epochs*((len(fit)+args.bs-1)//args.bs)*20
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.001,total_steps=steps,pct_start=.05,final_div_factor=50)
    metadata={'kind':args.kind,'config':vars(args),'fit_indices':fit.tolist(),'v1_selection_indices':val.tolist(),
              'parameter_count':params,'training':'Train only; no KD; no V2 reads',
              'recipe':'same 2layer H192 front-end unmix1/sside48/hier128, CE15+wcorr+0.1weightedMSE, full20kseq TBPTT1000',
              'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),HERE/'delta_model.py',HERE/'capacity_model.py')},
              'limitation':'1024seq/3epoch pilot by default; not a comparison to fully trained production models'}
    (work/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({'start':args.kind,'rows_per_epoch':len(fit)*20000,'params':params}),flush=True)
    best=-1.;history=[];start=time.perf_counter()
    order_rng=np.random.default_rng(args.seed+1)
    for ep in range(args.epochs):
        model.train();order=order_rng.permutation(fit);loss_sum=0.;nloss=0
        for batch,a in enumerate(range(0,len(order),args.bs)):
            ix=order[a:a+args.bs]
            x=torch.from_numpy(np.asarray(X[ix],np.float32)).cuda()
            y=torch.from_numpy(np.asarray(Y[ix],np.float32)).cuda().clamp(-2,2)
            rw=torch.from_numpy(np.asarray(PM[ix],np.float32)).cuda()+.1
            rw[:,:99]=0
            state=None
            for t in range(0,20000,1000):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):o,state=model(x[:,t:t+1000],state)
                state=detach(state);o=o.float();yy=y[:,t:t+1000].reshape(-1,2)
                rr=rw[:,t:t+1000].reshape(-1);ww=yy.abs()*rr[:,None];p=o[...,:2].reshape(-1,2)
                lg=o[...,2:].reshape(-1,2,15)
                ce=sum(F.cross_entropy(lg[:,k],torch.bucketize(yy[:,k].contiguous(),edges),reduction='none') for k in range(2))
                loss=wcorr_loss(p,yy,ww)+.1*(ww*(p-yy).square()).sum()/ww.sum().clamp_min(1e-8)+(ce*rr).sum()/rr.sum().clamp_min(1e-8)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step();sched.step();loss_sum+=float(loss.detach());nloss+=1
            if batch%16==0:
                print(json.dumps({'kind':args.kind,'epoch':ep+1,'batch':batch,'loss':loss_sum/nloss,'seconds':time.perf_counter()-start}),flush=True)
        scores,ss=evaluate(model,VX,VY,VM,val,args.bs)
        entry={'epoch':ep+1,'v1':scores,'mean':float(np.mean(scores)),'seconds':time.perf_counter()-start};history.append(entry)
        print(json.dumps(entry),flush=True)
        checkpoint={'kind':args.kind,'cfg':model.cfg,'dscale':ds,'sd':model.state_dict(),'history':history,'manifest':metadata}
        torch.save(checkpoint,work/'last.pt')
        if entry['mean']>best:
            best=entry['mean'];torch.save(checkpoint,work/'best.pt');np.save(work/'v1_best_moments.npy',ss)
        (work/'history.json').write_text(json.dumps(history,indent=2)+'\n')
    print(json.dumps({'done':args.kind,'best_v1':best,'seconds':time.perf_counter()-start}),flush=True)


if __name__=='__main__':main()
