"""Short graph scheduler diagnostic; three 16-batch runs, no saved checkpoints."""
import ast
import json
import os
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace
os.environ.setdefault('TORCH_NT','1');os.environ.setdefault('OMP_NUM_THREADS','1')
sys.path[:0]=['/workspace/cx','/workspace/cx/handoff/nov09_pipeline'];os.chdir('/workspace/cx')
import numpy as np
import torch
import common
from interleave_step import build_interleaved_step

torch.set_num_threads(1)
torch.cuda.set_per_process_memory_fraction(.055)
common.FASTSCAN[0]=True
source=Path('train.py').read_text();tree=ast.parse(source)
cls=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='GraphStep')
code=textwrap.dedent('\n'.join(source.splitlines()[cls.lineno-1:cls.end_lineno]))
ck=torch.load('runs/LE8T_s300.pt',map_location='cpu',weights_only=False)
X,Y=common.load('train');PM=np.load('data/train_pm.npy',mmap_mode='r')
ids=np.random.default_rng(9011).choice(common.splits()['fit'],64,replace=False).reshape(16,4)
inputs=[(np.asarray(X[ii]),np.asarray(Y[ii]),np.asarray(PM[ii])) for ii in ids]

def run(k,evals=1):
    torch.manual_seed(9011)
    model=common.Net(ck['dscale'],**ck['cfg']).cuda();model.load_state_dict(ck['sd']);model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.001,total_steps=320,pct_start=.05,anneal_strategy='cos',final_div_factor=50)
    a=SimpleNamespace(chunk=1000,wcw=1.,mse=.1,tick=0,dist=1.,nb=15,crps=0.,kd=0.,maskfloor=.1,rba=1.,kdmf=-1.,evals=evals,epochs=1.)
    def cel(lg,yy,edges):
        return sum(torch.nn.functional.cross_entropy(lg[:,i],torch.bucketize(yy[:,i].contiguous(),edges),reduction='none') for i in range(2))
    ns=dict(torch=torch,a=a,model=model,opt=opt,sched=sched,_swalr=lambda:None,
        _wcl=common.wcorr_loss,_cel=cel,dev='cuda',CLIP=2.,WARM=99,detach=common.detach,
        edges=torch.tensor(common.EDGES,device='cuda'),_tmap=torch.utils._pytree.tree_map,nb=16)
    exec(code,ns)
    runner=ns['GraphStep']() if k==0 else build_interleaved_step(ns['GraphStep'],ns,cohorts=k,verify=True)
    started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    boundary_steps=[]
    for b,(xx,yy,pm) in enumerate(inputs):
        ns['b']=b
        x=torch.tensor(xx.astype(np.float32),device='cuda')
        y=torch.tensor(yy.astype(np.float32),device='cuda').clamp(-2,2)
        M2=torch.tensor(pm.astype(np.float32),device='cuda')
        w=y.abs()*(.1+M2)[...,None];w[:,:99]=0
        runner.batch(x,y,w,M2,None,None,None,yce=y)
        if k:
            assert not runner.pending or b<15
            if (b+1)%(16//evals)==0 or b==15:
                assert not runner.pending
                assert runner.actual_steps==(b+1)*20
                boundary_steps.append((b+1,runner.actual_steps))
    torch.cuda.synchronize()
    sd={n:p.detach().cpu().clone() for n,p in model.state_dict().items()}
    steps=sorted(set(int(v['step']) for v in opt.state.values()))
    report=dict(k=k,evals=evals,optimizer_steps=steps,scheduler_steps=sched.last_epoch,
        seconds=time.monotonic()-started,max_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        max_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    if k:
        assert runner.actual_steps==320 and not runner.pending
        assert len(runner.order)==320 and len(set(runner.order))==320
        assert set(runner.order)=={(b,c) for b in range(16) for c in range(20)}
        report.update(actual_steps=runner.actual_steps,flush_sizes=runner.flush_sizes,
            state_checks=runner.state_checks,max_state_error=runner.max_state_error,
            checked_state_pointers=runner.checked_pointers,first_48_schedule=runner.order[:48])
        report['evaluation_boundary_steps']=boundary_steps
    assert steps==[320] and sched.last_epoch==320
    del runner,model,opt,sched,ns,x,y,M2,w
    import gc;gc.collect();torch.cuda.empty_cache()
    return sd,report

base,r0=run(0)
one,r1=run(1)
def differences(a,b):
    d={k:float((a[k].float()-b[k].float()).abs().max()) for k in a}
    return dict(max_abs=max(d.values()),nonidentical_tensors=sum(v>0 for v in d.values()),largest=sorted(d.items(),key=lambda t:t[1],reverse=True)[:5])
parity=differences(base,one)
assert parity['max_abs']<1e-7, parity
eight,r8=run(8)
changed=differences(base,eight)
assert changed['max_abs']>1e-6
eight_mid,r8mid=run(8,evals=3)
report=dict(original=r0,K1=r1,K8=r8,K8_mid_eval=r8mid,K1_vs_original=parity,K8_vs_original=changed,
    notes=['Diagnostic uses batch size4 to stay below2GiB during concurrent production training.',
           'K1 exact parameter parity; K8 changes update order but preserves320steps and every(cohort,chunk).',
           'Every captured state bank is detached, distinct from static graph state and all other cohorts.',
           'Eager forward versus graph state is checked at chunk0,1,19 for every interleaved cohort.'])
Path('handoff/nov09_pipeline/interleave_check.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
