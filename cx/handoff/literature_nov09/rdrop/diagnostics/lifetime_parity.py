"""Forty-update unused last_o lifetime parity, both arms private pools."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):os.environ[k]='1'
import gc
import hashlib
import json
from pathlib import Path
import sys
import textwrap
import time
import warnings
from types import SimpleNamespace
import numpy as np
import torch
ROOT=Path('/workspace/cx');HERE=Path(__file__).resolve().parent;RD=HERE.parent
sys.path[:0]=[str(ROOT),str(RD)];os.chdir(ROOT)
import common
from method import GRAPH_BODY,two_view_loss
torch.set_num_threads(1);common.FASTSCAN[0]=True
# Force TORCH_WARN_ONCE sites to emit in both arms, avoiding a false disappearance.
torch.set_warn_always(True)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
ck=torch.load(ROOT/'runs/LE8T_s300.pt',map_location='cpu',weights_only=False)
X=np.load(ROOT/'data/train_x.npy',mmap_mode='r');Y=np.load(ROOT/'data/train_y.npy',mmap_mode='r');M=np.load(ROOT/'data/train_pm.npy',mmap_mode='r')
ids=common.splits()['fit'][:32]
edges=torch.tensor(common.EDGES,device='cuda')
source=(ROOT/'train.py').read_text();lo=source.index('        def _body(s, first):');hi=source.index('        def batch(s, x, y, w, M2, tch, rbl, kdr, yce=None):',lo)
source=source[:lo]+GRAPH_BODY+source[hi:]
lo=source.index('    class GraphStep:');hi=source.index('    GS = GraphStep()',lo)
source=textwrap.dedent(source[lo:hi])
# Capture all forty post-update weights/gradients, including two warmup updates.
source=source.replace('opt.step(); sched.step(); _swalr(); tl += l','opt.step(); sched.step(); _swalr(); tl += l; record_step(l)')
assert source.count('record_step(l)')==2
def ce(z,y,e):return sum(torch.nn.functional.cross_entropy(z[:,k],torch.bucketize(y[:,k].contiguous(),e),reduction='none') for k in range(2))
def flat(xs):return torch.cat([v.detach().float().reshape(-1) for v in xs])

arms={}
for clear in (False,True):
    torch.manual_seed(300)
    model=common.Net(ck['dscale'],**ck['cfg']).cuda();model.load_state_dict(ck['sd']);model.train();model.odrop=.1
    params=list(model.parameters());records=[]
    def record_step(loss):
        records.append({'loss':float(loss),'weights':flat(params).cpu(),'grads':flat([p.grad for p in params]).cpu()})
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.001,total_steps=111420,pct_start=.05,final_div_factor=50)
    a=SimpleNamespace(amp=1,wcw=1.,mse=.1,dist=1.,maskfloor=.1,chunk=1000,kd=0,kdmf=-1.,rba=1.)
    scope=dict(torch=torch,model=model,opt=opt,sched=sched,a=a,dev='cuda',edges=edges,
               _wcl=torch.compile(common.wcorr_loss),_cel=torch.compile(ce),two_view_loss=two_view_loss,
               RD_ALPHA=0.,detach=common.detach,_tmap=torch.utils._pytree.tree_map,
               WARM=common.WARM,CLIP=common.CLIP,_swalr=lambda:None,record_step=record_step)
    code=source.replace('pool=pool, ','')
    if clear:
        needle='        ns = detach(ns)\n        loss.backward()'
        assert code.count(needle)==1
        code=code.replace(needle,'        ns = detach(ns)\n        model.last_o = None\n        loss.backward()')
    exec(compile(code,str(HERE/'lifetime_parity.py')+':GraphStep','exec'),scope)
    gs=scope['GraphStep']();torch.cuda.reset_peak_memory_stats();t0=time.monotonic()
    torch.manual_seed(12345)
    warning_context=warnings.catch_warnings(record=True); captured_warnings=warning_context.__enter__()
    warnings.simplefilter("always")
    for batch in range(2):
        ii=ids[batch*16:(batch+1)*16]
        x=torch.tensor(np.asarray(X[ii],dtype=np.float32),device='cuda')
        y=torch.tensor(np.asarray(Y[ii],dtype=np.float32),device='cuda').clamp(-2,2)
        pm=torch.tensor(np.asarray(M[ii],dtype=np.float32),device='cuda')
        rw=(pm+.1)*(torch.arange(20000,device='cuda')>=common.WARM)[None]
        w=y.abs()*rw[...,None]
        gs.batch(x,y,w,pm,None,None,None)
    torch.cuda.synchronize();assert len(records)==40
    warning_context.__exit__(None,None,None)
    tag='clear_last_o' if clear else 'original_lifetime'
    arms[tag]={'stream_warning_count':sum('AccumulateGrad' in str(v.message) for v in captured_warnings), 'warning_count':len(captured_warnings), 'warnings':sorted(set(str(v.message) for v in captured_warnings)), 'records':records,'rng':torch.cuda.get_rng_state().cpu(),
               'state':[v.detach().cpu() for v in torch.utils._pytree.tree_leaves(gs.state)],
               'elapsed_s':time.monotonic()-t0,'peak_allocated_gb':torch.cuda.max_memory_allocated()/1e9,
               'peak_reserved_gb':torch.cuda.max_memory_reserved()/1e9,
               'source_sha256':hashlib.sha256(code.encode()).hexdigest()}
    print(tag,len(records),arms[tag]['elapsed_s'],arms[tag]['peak_allocated_gb'],flush=True)
    del gs,scope,opt,sched,model,params,x,y,w,pm,rw
    gc.collect();torch.cuda.empty_cache()

sa=arms['original_lifetime'];pa=arms['clear_last_o']
result={'update_count':40,'new_sequences_after_updates':20,'alpha':0,'seed':12345,
        'max_loss_difference':max(abs(a['loss']-b['loss']) for a,b in zip(sa['records'],pa['records'])),
        'max_weight_difference':max(float((a['weights']-b['weights']).abs().max()) for a,b in zip(sa['records'],pa['records'])),
        'max_gradient_difference':max(float((a['grads']-b['grads']).abs().max()) for a,b in zip(sa['records'],pa['records'])),
        'final_state_difference':max(float((a-b).abs().max()) for a,b in zip(sa['state'],pa['state'])),
        'final_rng_identical':torch.equal(sa['rng'],pa['rng']),
        'arms':{k:{f:v[f] for f in ('elapsed_s','peak_allocated_gb','peak_reserved_gb','source_sha256','stream_warning_count','warning_count','warnings')} for k,v in arms.items()},
        'note':'Both arms use private pools; only clear_last_o drops the unused strong autograd reference before backward. Equality and warning removal do not prove the cause of the crash.'}
result['pass']=result['max_loss_difference']==0 and result['max_weight_difference']==0 and result['max_gradient_difference']==0 and result['final_state_difference']==0 and result['final_rng_identical']
(HERE/'lifetime_parity.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
assert result['pass'], 'Unused last_o clearing is not bit-identical over the tested forty updates.'
