"""Short authorized GPU QA: same-forward arms, graph/eager parity, state resets.

Models are temporary; no checkpoint or cache is saved. Two batches,40 optimizer
steps per run. The real launcher smoke is separate and uses SMOKE names.
"""
from __future__ import annotations
import ast
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import textwrap
import time
from types import SimpleNamespace
os.environ.setdefault('TORCH_NT','1');os.environ.setdefault('OMP_NUM_THREADS','1')
ROOT=Path('/workspace/cx');HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(HERE)];os.chdir(ROOT)
import numpy as np
import torch
import common
from replay_step import build_replay_step,private_pool_source

torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.075)
common.FASTSCAN[0]=True
source=private_pool_source((ROOT/'train.py').read_text());tree=ast.parse(source)
node=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='GraphStep')
code=textwrap.dedent('\n'.join(source.splitlines()[node.lineno-1:node.end_lineno]))
ck=torch.load(ROOT/'runs/LE8T_s300.pt',map_location='cpu',weights_only=False)
X,Y=common.load('train');PM=np.load(ROOT/'data/train_pm.npy',mmap_mode='r')
ids=np.random.default_rng(911109).choice(common.splits()['fit'],8,replace=False).reshape(2,4)
inputs=[(np.asarray(X[ii],dtype=np.float32),np.asarray(Y[ii],dtype=np.float32),
         np.asarray(PM[ii],dtype=np.float32)) for ii in ids]

def make(gradient,clear_last_o=True):
    torch.manual_seed(911109)
    model=common.Net(ck['dscale'],**ck['cfg']).cuda();model.load_state_dict(ck['sd']);model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.001,total_steps=40,pct_start=.1,
        anneal_strategy='cos',final_div_factor=50)
    a=SimpleNamespace(chunk=1000,wcw=1.,mse=.1,tick=0,dist=1.,nb=15,crps=0.,
        kd=0.,maskfloor=.1,rba=1.,kdmf=-1.,amp=1)
    def cel(lg,yy,edges):
        return sum(torch.nn.functional.cross_entropy(lg[:,i],
            torch.bucketize(yy[:,i].contiguous(),edges),reduction='none') for i in range(2))
    ns=dict(torch=torch,a=a,model=model,opt=opt,sched=sched,_swalr=lambda:None,
        _wcl=common.wcorr_loss,_cel=cel,dev='cuda',CLIP=2.,WARM=99,
        detach=common.detach,edges=torch.tensor(common.EDGES,device='cuda'),
        _tmap=torch.utils._pytree.tree_map)
    exec(code,ns)
    runner=ns['GraphStep']() if gradient is None else build_replay_step(ns['GraphStep'],ns,gradient=gradient,clear_last_o=clear_last_o)
    return model,opt,sched,runner,ns

def tensors(item):
    xx,yy,pm=item
    x=torch.tensor(xx,device='cuda');y=torch.tensor(yy,device='cuda').clamp(-2,2)
    m=torch.tensor(pm,device='cuda');w=y.abs()*(.1+m)[...,None];w[:,:99]=0
    F=dict(x=x,y=y,yt=y,w=w,rw=(.1+m)*(torch.arange(x.shape[1],device='cuda')>=99)[None].float())
    return x,y,m,w,F

def allocate(runner,x):
    z=lambda *sh:torch.zeros(*sh,device='cuda');B=x.shape[0]
    runner.sx=z(B,1000,112);runner.sy=z(B,1000,2);runner.syt=z(B,1000,2)
    runner.sw=z(B,1000,2);runner.srw=z(B*1000);runner.stt=z(B,1000,2)
    runner.swk=z(B*1000,1);runner.srx=z(B,256,112);runner.kd=False

def diff(a,b):
    ds={k:float((a[k].float()-b[k].float()).abs().max()) for k in a}
    return dict(max_abs=max(ds.values()),nonidentical_tensors=sum(x!=0 for x in ds.values()),
        largest=sorted(ds.items(),key=lambda t:t[1],reverse=True)[:5])

def clean():gc.collect();torch.cuda.empty_cache()

def one_step(gradient):
    model,opt,sched,runner,ns=make(gradient)
    x,y,m,w,F=tensors(inputs[0]);allocate(runner,x)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        _,state=model(x[:,:744],None)
    runner.state=common.detach(state);runner._load(1,F)
    assert torch.equal(runner.srx,x[:,744:1000])
    outputs=[]
    handle=model.register_forward_hook(lambda _,args,result:outputs.append(result[0].detach().clone()))
    loss,nextstate=runner._body(False);handle.remove()
    assert len(outputs)==3
    output=torch.cat(outputs[1:],1).cpu()
    grad=torch.cat([p.grad.reshape(-1) for p in model.parameters()]).cpu()
    # Snapshot raw previous row must point to1743, not1999 (all base features causal).
    assert torch.equal(nextstate[1],x[:,1743])
    assert all(not h.requires_grad for h in nextstate[0])
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        _,rs=model(runner.srx,runner.state)
        _,middle=model(runner.sx[:,:744],rs)
    for h,expected in zip(nextstate[0],middle[0]):assert torch.equal(h,expected)
    answer=(output,grad,float(loss),{'snapshot_position':1744,'same_state_verified':True})
    del model,opt,sched,runner,ns,x,y,m,w,F,state,outputs,nextstate,middle,rs,output,grad
    clean();return answer

def run(gradient,graph,clear_last_o=True):
    model,opt,sched,runner,ns=make(gradient,clear_last_o=clear_last_o)
    tmap=torch.utils._pytree.tree_map
    started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    losses=[];reset_checks=0;state_pointer_checks=0
    for b,item in enumerate(inputs):
        x,y,m,w,F=tensors(item)
        if graph:
            loss=runner.batch(x,y,w,m,None,None,None,yce=y)
        else:
            if b==0:allocate(runner,x)
            loss=torch.zeros((),device='cuda')
            for c in range(20):
                for p in model.parameters():p.grad=None
                runner._load(c,F)
                if c:assert torch.equal(runner.srx,x[:,c*1000-256:c*1000])
                ll,st=runner._body(c==0);opt.step();sched.step()
                runner.state=tmap(lambda v:v.clone(),st);loss+=ll
                for dest,src in zip(runner.state[0],st[0]):
                    assert dest.data_ptr()!=src.data_ptr();state_pointer_checks+=1
        losses.append(float(loss))
        # A completed batch snapshot refers to19744, and chunk0 starts fresh.
        if gradient is not None:
            assert torch.equal(runner.state[1],x[:,19743]);reset_checks+=1
    torch.cuda.synchronize()
    sd={n:p.detach().cpu().clone() for n,p in model.state_dict().items()}
    sd.update({'gradient::'+n:p.grad.detach().cpu().clone() for n,p in model.named_parameters()
        if p.grad is not None})
    sd.update({'state::'+str(i):v.detach().cpu().clone()
        for i,v in enumerate(torch.utils._pytree.tree_flatten(runner.state)[0])})
    steps=sorted(set(int(v['step']) for v in opt.state.values()))
    assert steps==[40] and sched.last_epoch==40
    report=dict(gradient=gradient,graph=graph,optimizer_steps=steps,scheduler_steps=sched.last_epoch,
        clear_last_o=clear_last_o,
        seconds=time.monotonic()-started,batch_losses=losses,
        max_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        max_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
        snapshot_checks=reset_checks,detached_clone_pointer_checks=state_pointer_checks)
    if graph:
        pools={str(k):runner.g[k][0].pool() for k in (True,False)}
        assert pools['True']!=pools['False'],'Captures unexpectedly share allocator pool'
        report['graph_pool_ids']=pools
    if gradient is not None and graph:
        assert runner.actual_steps==40 and runner.batches==2
        report.update(actual_steps=runner.actual_steps,new_rows=runner.new_rows,replayed_rows=runner.replayed_rows)
    del model,opt,sched,runner,ns,x,y,m,w,F
    clean();return sd,report

def main():
    started=time.monotonic()
    out0,g0,l0,s0=one_step(False);out1,g1,l1,s1=one_step(True)
    assert torch.equal(out0,out1) and l0==l1,'Forward/loss confound between arms'
    delta=float((g1-g0).norm()/g1.norm())
    assert delta>1e-5,'Replay gradient did not reach parameters'
    report={'same_weight_arms':dict(output_bit_identical=True,loss_equal=True,loss=l0,
        clipped_gradient_relative_difference=delta,snapshots=[s0,s1]),'runs':{}}
    for mode in (False,True):
        eager,re=run(mode,False);graph,rg=run(mode,True);comparison=diff(eager,graph)
        assert comparison['max_abs']<2e-6,comparison
        retained,rr=run(mode,True,clear_last_o=False);lifetime_parity=diff(graph,retained)
        assert lifetime_parity['max_abs']==0,lifetime_parity
        report['runs'][str(mode)]=dict(eager=re,graph=rg,graph_vs_eager=comparison,
            graph_retained_last_o=rr,lifetime_clear_vs_retain=lifetime_parity)
    _,rb=run(None,True);report['baseline_graph']=rb
    report['seconds']=time.monotonic()-started
    report['status']='passed'
    report['cuda_graph_pools']='private_per_first_continuing'
    report['clear_last_o_before_backward']=True
    report['source_hashes']={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT/'train.py',ROOT/'common.py',HERE/'replay_step.py',HERE/'train_replay.py')}
    report['limits']=['Batch4 smoke; throughput includes graph capture and is not steady-state batch16.',
        'Both experimental arms split new rows744+256; therefore legacy baseline shape is not a sole causal comparator.',
        'No checkpoint/cache/core writes; temporary optimizer updates only for integration QA.']
    (HERE/'replay_check_private.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
