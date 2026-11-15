"""Fixed-weight gradient autocorrelation probe; never updates model parameters.

Eight disjoint balanced cohorts, sixteen sequences each, twenty ordered chunks.
Full gradients are exact; per-regime contributions use the chain rule through
the same globally normalized loss, then a fixed CountSketch for compact storage.
All inputs are official train data and all inference remains causal per sequence.
"""
from __future__ import annotations
import os
os.environ.setdefault('TORCH_NT','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,'/workspace/cx')
os.chdir('/workspace/cx')
import numpy as np
import torch
import common
from common import Net, load, splits, wcorr_loss, EDGES, detach

OUT=Path('/workspace/cx/handoff/nov09_pipeline')
torch.set_num_threads(1)
torch.cuda.set_per_process_memory_fraction(.04)
common.FASTSCAN[0]=True
torch.manual_seed(9119)
rng=np.random.default_rng(9119)
X,Y=load('train');PM=np.load('data/train_pm.npy',mmap_mode='r')
units=np.load('data/train_unit.npy');fit=splits()['fit']
reg=np.argmin(np.abs(units[:,None]-np.array([.125,.241,.469,.657])[None]),1)
cohorts=np.empty((8,16),np.int64)
for r in range(4):
    ids=rng.choice(fit[reg[fit]==r],32,replace=False)
    cohorts[:,r*4:(r+1)*4]=ids.reshape(8,4)
assert len(np.unique(cohorts))==128
ck=torch.load('runs/LE8T_s300.pt',map_location='cpu',weights_only=False)
model=Net(ck['dscale'],**ck['cfg']).cuda();model.load_state_dict(ck['sd']);model.train()
params=list(model.parameters());P=sum(p.numel() for p in params)
edges=torch.tensor(EDGES,device='cuda')
G=np.empty((8,20,P),np.float32)
SK=8192;bucket=rng.integers(0,SK,size=P);sign=rng.choice(np.array([-1.,1.],np.float32),P)
RG=np.empty((8,20,4,SK),np.float32)
norm=np.empty((8,20,4),np.float32)
losses=np.empty((8,20),np.float32)
started=time.monotonic();torch.cuda.reset_peak_memory_stats()
for co,ids in enumerate(cohorts):
    state=None
    # Only one 1000-row chunk is materialized on the GPU at a time.
    xx=np.asarray(X[ids]);yy=np.asarray(Y[ids]);pm=np.asarray(PM[ids])
    regions=torch.tensor(reg[ids],device='cuda')
    for c in range(20):
        sl=slice(c*1000,(c+1)*1000)
        x=torch.as_tensor(xx[:,sl].astype(np.float32),device='cuda')
        y=torch.as_tensor(yy[:,sl].astype(np.float32),device='cuda').clamp(-2,2)
        rw=.1+torch.as_tensor(pm[:,sl].astype(np.float32),device='cuda')
        if c==0:rw[:,:99]=0
        w=y.abs()*rw[...,None]
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            out,state=model(x,state)
        state=detach(state)
        pred=out[...,:2].reshape(-1,2);lg=out[...,2:].reshape(-1,2,15)
        yt=y.reshape(-1,2);wt=w.reshape(-1,2)
        ce=sum(torch.nn.functional.cross_entropy(lg[:,k],torch.bucketize(yt[:,k].contiguous(),edges),reduction='none') for k in range(2))
        loss=wcorr_loss(pred,yt,wt)+.1*(wt*(pred-yt).square()).sum()/wt.sum()+(ce*rw.reshape(-1)).sum()/rw.sum()
        gout,=torch.autograd.grad(loss,out,retain_graph=True)
        full=np.zeros(P,np.float32)
        for r in range(4):
            # This is each regime's additive contribution to the ORIGINAL
            # pooled loss gradient, not four separately normalized losses.
            gr=torch.autograd.grad(out,params,grad_outputs=gout*(regions==r)[:,None,None],retain_graph=r<3)
            flat=torch.cat([v.reshape(-1).float() for v in gr]).cpu().numpy()
            full+=flat
            norm[co,c,r]=np.linalg.norm(flat)
            RG[co,c,r]=np.bincount(bucket,weights=flat*sign,minlength=SK)
        G[co,c]=full;losses[co,c]=float(loss)
        del gout,gr,flat,out,loss
    print(json.dumps(dict(event='cohort_done',cohort=co,seconds=round(time.monotonic()-started,2),
        max_allocated_mib=torch.cuda.max_memory_allocated()/2**20,max_reserved_mib=torch.cuda.max_memory_reserved()/2**20)),flush=True)
del model
torch.cuda.empty_cache()

def cos(a,b):
    return np.sum(a*b,axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)+1e-30)

def summarize(g):
    # Work in fp64 only for scalar summaries; fp32 vectors suffice at this size.
    mean=g.mean((0,1),keepdims=True)
    centered=g-mean
    cohortcenter=g-g.mean(1,keepdims=True)
    result={}
    for label,x in [('raw',g),('global_centered',centered),('cohort_centered',cohortcenter)]:
        same=cos(x[:,:-1],x[:,1:])
        between=cos(x[:-1],x[1:])
        means=same.mean(1)
        result[label]=dict(adjacent_same_cohort_mean=float(same.mean()),adjacent_same_cohort_median=float(np.median(same)),
            different_cohorts_same_chunk_mean=float(between.mean()),different_cohorts_same_chunk_median=float(np.median(between)),
            difference=float(same.mean()-between.mean()),same_cohort_mean_by_cohort=means.tolist(),
            same_cohort_lag_means={str(l):float(cos(x[:,:-l],x[:,l:]).mean()) for l in [1,2,4,8,12]})
    energy=np.mean(np.sum(centered*centered,axis=-1),dtype=np.float64)
    cohortmean=centered.mean(1)
    cohort_energy=np.mean(np.sum(cohortmean*cohortmean,axis=-1),dtype=np.float64)
    result['variance']=dict(centered_gradient_mean_energy=float(energy),
        persistent_cohort_fraction=float(cohort_energy/(energy+1e-30)),
        mean_gradient_energy=float(np.sum(mean*mean,dtype=np.float64)))
    # At fixed weights this isolates the effect of gradient order on Adam's
    # first-moment noise. It is not a predicted score or actual optimizer test.
    energies={}
    for label,stream in [('cohort_major',centered.reshape(-1,centered.shape[-1])),
                         ('chunk_major',centered.swapaxes(0,1).reshape(-1,centered.shape[-1]))]:
        mom=np.zeros(stream.shape[-1],np.float32);es=[]
        for v in stream:
            mom=.9*mom+.1*v;es.append(float(np.dot(mom,mom)))
        energies[label]=float(np.mean(es[20:]))
    result['adam_beta09_centered_moment_energy']=dict(**energies,
        chunk_over_cohort_ratio=energies['chunk_major']/max(energies['cohort_major'],1e-30))
    return result

report=dict(checkpoint='LE8T_s300',cohorts=cohorts.tolist(),parameters=P,chunk=1000,sequences_per_cohort=16,
    cohort_count=8,loss='current wcorr + 0.1 weighted MSE + mask-weighted CE; bf16 forward',
    notes=['No optimizer updates; all gradients measured at the same checkpoint.',
        'Cohorts balanced with 4 sequences per regime; actual sampler has variable regime composition.',
        'Global-centering removes the shared mean gradient. Cohort-centering also removes persistent sequence effects.',
        'Per-regime gradients are exact additive contributions to the pooled loss, then CountSketch(8192).',
        'Interleaving increases parameter staleness of carried states; this probe does not establish a training gain.'],
    full_gradient=summarize(G),per_regime={str(r):summarize(RG[:,:,r]) for r in range(4)},
    mean_loss=float(losses.mean()),elapsed_seconds=time.monotonic()-started,
    max_allocated_mib=torch.cuda.max_memory_allocated()/2**20,max_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
np.savez(OUT/'interleave_gradient_sketch.npz',cohorts=cohorts,regime_gradient_sketch=RG,regime_gradient_norm=norm,losses=losses)
(OUT/'interleave_probe.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
