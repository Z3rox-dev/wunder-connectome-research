"""Independent smoke of R-Drop. No saved model or long training run.

Only writes this folder's review artifacts. Uses real Train inputs and the
frozen historical checkpoint; benchmark optimizer updates are on a throwaway
copy and are never exported.
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['TORCH_NT'] = '1'
import copy
import gc
import hashlib
import json
from pathlib import Path
import sys
import textwrap
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = Path('/workspace/cx')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
os.chdir(ROOT)
import numpy as np
import torch
import common
from method import supervised, symmetric_kl, two_view_loss, GRAPH_BODY

torch.set_num_threads(1)
torch.manual_seed(91109)
dev = 'cuda'
common.FASTSCAN[0] = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
out = {'source_hashes': {f: hashlib.sha256((HERE/f).read_bytes()).hexdigest()
                         for f in ['method.py', 'train_rdrop.py', 'PROTOCOL.txt']},
       'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(),
       'scope': 'real Train inputs; benchmark updates throwaway model only; no checkpoint written'}

def emit(key, value):
    out[key] = value
    (HERE/'smoke_review.json').write_text(json.dumps(out, indent=2)+'\n')
    print(key, json.dumps(value), flush=True)

def ce(lg, yy, edges):
    return sum(torch.nn.functional.cross_entropy(lg[:, k], torch.bucketize(yy[:, k].contiguous(), edges), reduction='none') for k in range(2))

def flatgrad(model):
    return torch.cat([p.grad.detach().float().reshape(-1) for p in model.parameters() if p.grad is not None])

def gradcmp(a, b):
    return {'max_abs': float((a-b).abs().max()),
            'rel_l2': float((a-b).norm()/a.norm().clamp_min(1e-30)),
            'cosine': float(torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=0))}

def statecmp(a,b):
    aa,sa=torch.utils._pytree.tree_flatten(a);bb,sb=torch.utils._pytree.tree_flatten(b)
    assert sa == sb
    return max([float((x.float()-y.float()).abs().max()) for x,y in zip(aa,bb) if isinstance(x,torch.Tensor)]+[0.])

ck = torch.load(ROOT/'runs/LE8T_s300.pt', map_location='cpu', weights_only=False)
model = common.Net(ck['dscale'], **ck['cfg']).cuda()
model.load_state_dict(ck['sd'])
emit('cfg', ck['cfg'])
X=np.load(ROOT/'data/train_x.npy',mmap_mode='r')
Y=np.load(ROOT/'data/train_y.npy',mmap_mode='r')
M=np.load(ROOT/'data/train_pm.npy',mmap_mode='r')
units=np.load(ROOT/'data/train_unit.npy')
reg=np.argmin(abs(units[:,None]-np.array([.125,.241,.469,.657])),axis=1)
fit=common.splits()['fit']
ids=np.concatenate([fit[reg[fit]==r][:4] for r in range(4)])
x=torch.as_tensor(np.array(X[ids,:2000],dtype=np.float32),device=dev)
y=torch.as_tensor(np.array(Y[ids,:2000],dtype=np.float32),device=dev).clamp(-2,2)
pm=torch.as_tensor(np.array(M[ids,:2000],dtype=np.float32),device=dev)
rw=(pm+.1)*(torch.arange(2000,device=dev)>=common.WARM)[None]
w=y.abs()*rw[...,None]
edges=torch.tensor(common.EDGES,device=dev)
emit('data',{'seqids':ids.tolist(),'batch':16,'chunk':1000,'source':'train','mask':'train_pm+.1, warm-up excluded'})

# Pure formula tests, independent of network or precision.
za=torch.randn(19,2,15,device=dev,requires_grad=True)
zb=torch.randn(19,2,15,device=dev,requires_grad=True)
klab=symmetric_kl(za,zb)
la=za.log_softmax(-1);lb=zb.log_softmax(-1)
ref=.5*((la.exp()*(la-lb)).sum((-1,-2))+(lb.exp()*(lb-la)).sum((-1,-2)))
klab.sum().backward()
formula={'reference_max_abs':float((klab-ref).abs().max()),
         'symmetry_max_abs':float((klab-symmetric_kl(zb,za)).abs().max()),
         'equal_max_abs':float(symmetric_kl(za,za).abs().max()),
         'min_kl':float(klab.min()),'gradient_a_norm':float(za.grad.norm()),'gradient_b_norm':float(zb.grad.norm())}
assert formula['reference_max_abs']<1e-6 and formula['symmetry_max_abs']==0 and formula['equal_max_abs']==0
assert formula['gradient_a_norm']>0 and formula['gradient_b_norm']>0
emit('kl_formula',formula)

# p=0 strict FP32 and observed BF16 accumulation difference, first/continuing state.
model.train();model.odrop=0.
for amp in [False,True]:
    for continuing in [False,True]:
        xx=x[:4,:256]; yy=y[:4,:256]; ww=w[:4,:256]; rr=rw[:4,:256]
        state=None
        if continuing:
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
                _,state=model(x[:4,:128],None)
            state=common.detach(state)
        model.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):o,s=model(xx,state)
        loss,_=supervised(o,yy,ww,rr,edges,common.wcorr_loss,ce)
        loss.backward(); g1=flatgrad(model).clone(); l1=float(loss)
        model.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
            a,sa=model(xx,state);b,sb=model(xx,state)
        dual,kl=two_view_loss(a,b,yy,ww,rr,edges,common.wcorr_loss,ce,alpha=1.)
        dual.backward();g2=flatgrad(model)
        d={'loss_single':l1,'loss_dual':float(dual),'loss_diff':float(dual)-l1,
           'output_difference':float((a-b).abs().max()),'state_difference':statecmp(sa,sb),
           'kl':float(kl),'gradient':gradcmp(g1,g2)}
        assert d['loss_diff']==0 and d['kl']==0 and d['output_difference']==0 and d['state_difference']==0
        assert d['gradient']['rel_l2']<(0.01 if amp else 2e-5)
        emit(f'no_drop_amp{int(amp)}_continuing{int(continuing)}',d)
        del o,s,a,b,sa,sb,loss,dual,kl,g1,g2,state

# Identical incoming states; output dropout must not mutate/re-randomize state.
model.train();model.odrop=.1
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    _,state=model(x[:4,:256],None)
    before=torch.utils._pytree.tree_map(lambda v:v.clone(),state)
    a,sa=model(x[:4,256:512],state)
    b,sb=model(x[:4,256:512],state)
state_test={'output_rmse':float((a-b).square().mean().sqrt()),
            'incoming_mutation':statecmp(before,state),'returned_state_difference':statecmp(sa,sb)}
assert state_test['output_rmse']>0 and state_test['incoming_mutation']==0 and state_test['returned_state_difference']==0
emit('state_and_dropout',state_test)
model.eval()
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    model.odrop=.1;a,sa=model(x[:4,:256],None)
    model.odrop=0.;b,sb=model(x[:4,:256],None)
eval_test={'max_abs':float((a-b).abs().max()),'state_difference':statecmp(sa,sb)}
assert eval_test['max_abs']==0 and eval_test['state_difference']==0
emit('eval_identity',eval_test)
del a,b,sa,sb,state,before
model.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()

# Capture dual full forwards, with fixed x/state and no optimizer update.
# Replay differences then identify stochastic masks, not drifting weights/state.
model.train();model.odrop=.1
sx=x[:4,:256].contiguous();stream=torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream),torch.no_grad():
    for _ in range(3):
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            a,_=model(sx,None);b,_=model(sx,None)
torch.cuda.current_stream().wait_stream(stream)
g=torch.cuda.CUDAGraph()
with torch.cuda.graph(g),torch.no_grad():
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        aa,_=model(sx,None);bb,_=model(sx,None)
    captured_a=aa.clone();captured_b=bb.clone()
replays=[]
for _ in range(4):
    g.replay();torch.cuda.synchronize()
    replays.append((captured_a.cpu().clone(),captured_b.cpu().clone()))
rng={'branch_rmse':[float((a-b).square().mean().sqrt()) for a,b in replays],
     'replay_a_rmse':[float((replays[i][0]-replays[i-1][0]).square().mean().sqrt()) for i in range(1,4)],
     'fixed_inputs_and_weights':True}
assert min(rng['branch_rmse'])>0 and min(rng['replay_a_rmse'])>0
emit('capture_rng',rng)
del g,aa,bb,captured_a,captured_b,replays,a,b,model
gc.collect();torch.cuda.empty_cache()

# Extract actual GraphStep class from canonical train.py and replace only body,
# just as train_rdrop.py does. This includes two warm-up optimizer updates,
# shared graph pool, first/continuing graphs, state copies and eager scheduler.
source=(ROOT/'train.py').read_text()
start=source.index('        def _body(s, first):')
end=source.index('        def batch(s, x, y, w, M2, tch, rbl, kdr, yce=None):',start)
source=source[:start]+GRAPH_BODY+source[end:]
start=source.index('    class GraphStep:')
end=source.index('    GS = GraphStep()',start)
cls=textwrap.dedent(source[start:end])
emit('actual_graphstep_sha256',hashlib.sha256(cls.encode()).hexdigest())
for alpha in [0.,1.]:
    model=common.Net(ck['dscale'],**ck['cfg']).cuda();model.load_state_dict(ck['sd'])
    model.train();model.odrop=.1
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.001,total_steps=100,pct_start=.05,final_div_factor=50)
    a=SimpleNamespace(amp=1,wcw=1.,mse=.1,dist=1.,maskfloor=.1,chunk=1000,kd=0,kdmf=-1.,rba=1.)
    ns=dict(torch=torch,model=model,opt=opt,sched=sched,a=a,dev=dev,edges=edges,
            _wcl=torch.compile(common.wcorr_loss),_cel=torch.compile(ce),
            two_view_loss=two_view_loss,RD_ALPHA=alpha,detach=common.detach,
            _tmap=torch.utils._pytree.tree_map,WARM=common.WARM,CLIP=common.CLIP,_swalr=lambda:None)
    exec(compile(cls,str(ROOT/'train.py')+':independent_rdrop_smoke','exec'),ns)
    gs=ns['GraphStep']()
    torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter();loss=gs.batch(x,y,w,pm,None,None,None);torch.cuda.synchronize()
    capture_s=time.perf_counter()-t0
    # Ten two-chunk batches = twenty optimizer steps, then discard weights.
    ts=[];losses=[]
    for _ in range(10):
        t0=time.perf_counter();ll=gs.batch(x,y,w,pm,None,None,None);torch.cuda.synchronize()
        ts.append(time.perf_counter()-t0);losses.append(float(ll)/2)
    stats={'alpha':alpha,'batch':16,'chunk':1000,'timed_steps':20,
           'seconds_per_step_median':float(np.median(ts)/2),
           'seconds_per_step_mean':float(np.mean(ts)/2),
           'capture_and_warmup_s':capture_s,
           'peak_allocated_gb':torch.cuda.max_memory_allocated()/1e9,
           'peak_reserved_gb':torch.cuda.max_memory_reserved()/1e9,
           'initial_loss_per_chunk':float(loss)/2,'final_loss_per_chunk':losses[-1],
           'all_finite':bool(np.isfinite(losses).all()),
           'note':'short disposable benchmark; not a score or model selection'}
    assert stats['all_finite']
    emit(f'actual_graph_benchmark_alpha{int(alpha)}',stats)
    del gs,ns,opt,sched,model,ll,loss
    gc.collect();torch.cuda.empty_cache()
emit('status','PASS')
