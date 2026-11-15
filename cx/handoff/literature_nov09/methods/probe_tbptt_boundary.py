"""Root-authorized fixed-weight GPU diagnostic, never an optimizer step.

Every variant executes the identical FP32 forward partition. Only state detach
locations differ; exact output parity is required before gradient comparison.
Primary sources and preregistered scope are in tbptt_probe_protocol.json.
"""
from __future__ import annotations
import os
os.environ.setdefault('TORCH_NT','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import gc
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time
import textwrap
import types
import numpy as np
import torch

ROOT=Path('/workspace/cx');HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import common

VARIANTS={'full2000':None,'detach1000':1000,'replay128':872,'replay256':744}
PARTITION=[744,128,128,1000]

def enable_connected_state(model):
    # The production MinGRUNet also detaches inside forward. Remove only that
    # statement in this process, otherwise a nominal full-BPTT comparison is null.
    assert isinstance(model.rnn,common.MinGRUNet)
    source=textwrap.dedent(inspect.getsource(common.MinGRUNet.forward))
    assert source.count('hs.append(hT.detach())')==1
    source=source.replace('hs.append(hT.detach())','hs.append(hT)')
    namespace=dict(common.__dict__)
    exec(compile(source,'<diagnostic-connected-MinGRUNet-forward>','exec'),namespace)
    model.rnn.forward=types.MethodType(namespace['forward'],model.rnn)

def digest(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def stat(a,b):
    # b is the full2000 reference. No per-vector rescaling in primary error.
    a=a.astype(np.float64);b=b.astype(np.float64)
    aa=float(np.dot(a,a));bb=float(np.dot(b,b));ab=float(np.dot(a,b))
    err=float(np.sqrt(np.sum((a-b)**2)))
    return {'cosine':ab/(np.sqrt(aa*bb)+1e-30),
            'relative_error':err/(np.sqrt(bb)+1e-30),
            'candidate_norm':float(np.sqrt(aa)),
            'reference_norm':float(np.sqrt(bb)),
            'difference_norm':err}

def loss_parts(out,y,rw):
    pred=out[...,:2].reshape(-1,2);yy=y.reshape(-1,2)
    w=(y.abs()*rw[...,None]).reshape(-1,2)
    lg=out[...,2:].reshape(-1,2,15)
    edges=torch.tensor(common.EDGES,device=out.device)
    ce=sum(torch.nn.functional.cross_entropy(lg[:,k],
        torch.bucketize(yy[:,k].contiguous(),edges),reduction='none') for k in range(2))
    pm=common.wcorr_loss(pred,yy,w)+.1*(w*(pred-yy).square()).sum()/w.sum()
    ce=(ce*rw.reshape(-1)).sum()/rw.sum()
    return pm,ce

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--cohorts',type=int,default=8)
    ap.add_argument('--checkpoints',nargs='+',default=['LE8T_s300','LE8T_s400'])
    ap.add_argument('--report',type=Path,default=HERE/'tbptt_boundary_results.json')
    args=ap.parse_args()
    assert 1<=args.cohorts<=8
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.075)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    common.FASTSCAN[0]=True
    rng=np.random.default_rng(911109);torch.manual_seed(911109)
    x,y=common.load('train');pm=np.load(ROOT/'data/train_pm.npy',mmap_mode='r')
    hold=common.splits()['hold'];units=np.load(ROOT/'data/train_unit.npy')
    regime=np.argmin(np.abs(units[:,None]-np.array([.125,.241,.469,.657])[None]),1)
    cohorts=np.stack([rng.choice(hold[regime[hold]==r],args.cohorts,replace=False)
        for r in range(4)],axis=1)
    report={'status':'running','protocol':'tbptt_probe_protocol.json','cohorts':cohorts.tolist(),
        'output_parity_required':'bit-identical','precision':'FP32, TF32 off',
        'partition':PARTITION,'checkpoints':{},'optimizer_updates':0,
        'isolated_forward_change':'MinGRUNet hs.append(hT.detach()) -> hs.append(hT); no source file edited'}
    started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    try:
        for name in args.checkpoints:
            ck=torch.load(ROOT/'runs'/f'{name}.pt',map_location='cpu',weights_only=False)
            model=common.Net(ck['dscale'],**ck['cfg']).cuda();model.load_state_dict(ck['sd'])
            model.eval()
            enable_connected_state(model)
            assert not model.tick and model.dist==15 and not model.period
            before=digest(model)
            parameters=list(model.named_parameters());params=[p for _,p in parameters]
            slices={};offset=0
            for n,p in parameters:slices[n]=slice(offset,offset+p.numel());offset+=p.numel()
            rows=[];sums={}
            for co,ids in enumerate(cohorts):
                start=[1000,5000,10000,16000][co%4]
                state=None
                with torch.no_grad():
                    for t in range(0,start,1000):
                        xx=torch.tensor(np.asarray(x[ids,t:t+1000],dtype=np.float32),device='cuda')
                        _,state=model(xx,state)
                state=common.detach(state)
                xx=torch.tensor(np.asarray(x[ids,start:start+2000],dtype=np.float32),device='cuda')
                yy=torch.tensor(np.asarray(y[ids,start+1000:start+2000],dtype=np.float32),device='cuda').clamp(-2,2)
                rw=.1+torch.tensor(np.asarray(pm[ids,start+1000:start+2000],dtype=np.float32),device='cuda')
                reference=None;refout=None
                record={'cohort':co,'sequence_ids':ids.tolist(),'window_start':start,'variants':{}}
                for variant,cut in VARIANTS.items():
                    st=state;at=0
                    for length in PARTITION:
                        out,st=model(xx[:,at:at+length],st);at+=length
                        assert all(h.requires_grad for h in st[0]),'Unexpected internal state detach'
                        if at==cut:st=common.detach(st)
                    if refout is None:refout=out.detach().clone()
                    parity=bool(torch.equal(out.detach(),refout))
                    assert parity,(name,co,variant,float((out-refout).abs().max()))
                    lp,lc=loss_parts(out,yy,rw)
                    gp,=torch.autograd.grad(lp,out,retain_graph=True)
                    gc_,=torch.autograd.grad(lc,out,retain_graph=True)
                    gt=gp+gc_
                    upstream={'pearson_mse':gp,'ce':gc_}
                    for r in range(4):
                        mask=torch.zeros(4,1,1,device='cuda');mask[r]=1
                        upstream[f'regime{r}']=gt*mask
                    mask=torch.zeros(1,1000,1,device='cuda');mask[:,:64]=1
                    upstream['first64']=gt*mask
                    mask=torch.zeros(1,1000,1,device='cuda');mask[:,:256]=1
                    upstream['first256']=gt*mask
                    gradients={}
                    for k,(component,gout) in enumerate(upstream.items()):
                        gs=torch.autograd.grad(out,params,grad_outputs=gout,
                            retain_graph=k<len(upstream)-1,allow_unused=True)
                        gradients[component]=torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                            for p,g in zip(params,gs)]).detach().cpu().numpy()
                    gradients['total']=gradients['pearson_mse']+gradients['ce']
                    gradients['after256']=gradients['total']-gradients['first256']
                    assert all(np.isfinite(g).all() for g in gradients.values())
                    for component,g in gradients.items():
                        sums.setdefault(variant,{}).setdefault(component,np.zeros_like(g))
                        sums[variant][component]+=g
                    if reference is None:reference=gradients
                    comparisons={component:stat(g,reference[component]) for component,g in gradients.items()}
                    per_parameter={n:stat(gradients['total'][s],reference['total'][s]) for n,s in slices.items()}
                    record['variants'][variant]={'bit_identical_forward':parity,
                        'loss_pearson_mse':float(lp.detach()),'loss_ce':float(lc.detach()),
                        'components':comparisons,'parameters':per_parameter}
                    del out,st,lp,lc,gp,gc_,gt,upstream,gradients,gs
                rows.append(record)
                del xx,yy,rw,state,reference,refout
                print(json.dumps({'checkpoint':name,'cohort_done':co,
                    'detach_error':record['variants']['detach1000']['components']['total']['relative_error'],
                    'replay128_error':record['variants']['replay128']['components']['total']['relative_error'],
                    'replay256_error':record['variants']['replay256']['components']['total']['relative_error'],
                    'seconds':round(time.monotonic()-started,2)}),flush=True)
            summary={}
            for variant in VARIANTS:
                bycomponent={}
                for component in sums[variant]:
                    items=[r['variants'][variant]['components'][component] for r in rows]
                    bycomponent[component]={'relative_error_median':float(np.median([z['relative_error'] for z in items])),
                        'relative_error_mean':float(np.mean([z['relative_error'] for z in items])),
                        'relative_error_max':float(max(z['relative_error'] for z in items)),
                        'cosine_mean':float(np.mean([z['cosine'] for z in items])),
                        'mean_gradient_comparison':stat(sums[variant][component],sums['full2000'][component])}
                summary[variant]=bycomponent
            assert before==digest(model),'Parameters or buffers changed during probe.'
            report['checkpoints'][name]={'weights_unchanged':True,'state_sha256':before,
                'parameter_count':offset,'cohorts':rows,'summary':summary}
            args.report.write_text(json.dumps(report,indent=2)+'\n')
            del model,parameters,params,sums,ck
            gc.collect();torch.cuda.empty_cache()
        report['status']='passed'
    except BaseException as exc:
        report.update(status='failed',error=repr(exc));raise
    finally:
        report['seconds']=time.monotonic()-started
        report['max_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
        report['max_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
        report['scope_note']='Fixed-weight parameter-gradient diagnostic, not a score improvement; per-regime and time slices are additive contributions to the SAME pooled loss.'
        args.report.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='checkpoints'}),flush=True)

if __name__=='__main__':main()
