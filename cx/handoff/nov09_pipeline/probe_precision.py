"""Cheap numerical/gradient audit and throughput estimate; no optimizer updates."""
import json
import os
from pathlib import Path
import sys
import time
sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import numpy as np
import torch
import common
from common import Net, load, splits, wcorr_loss, EDGES, WARM
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
common.FASTSCAN[0] = True
torch.manual_seed(307)
ck = torch.load('runs/LE8T_s300.pt', map_location='cpu', weights_only=False)
m = Net(ck['dscale'], **ck['cfg']).cuda()
m.load_state_dict(ck['sd'])
m.train()
X, Y = load('train')
PM = np.load('data/train_pm.npy', mmap_mode='r')
fit = splits()['fit']
u = np.load('data/train_unit.npy')
ids = np.concatenate([fit[np.abs(u[fit] - t) < .03][:4] for t in [.125,.241,.469,.657]])
x = torch.as_tensor(np.asarray(X[ids, :1000]).astype(np.float32), device='cuda')
y = torch.as_tensor(np.asarray(Y[ids, :1000]).astype(np.float32), device='cuda').clamp(-2,2)
rw = .1 + torch.as_tensor(np.asarray(PM[ids, :1000]).astype(np.float32), device='cuda')
rw[:, :WARM] = 0
w = y.abs() * rw[..., None]
edges = torch.tensor(EDGES, device='cuda')
output = {'ids': ids.tolist()}

with torch.no_grad():
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=False):
        uf = m.feat.um(x, x[:,0]).float()
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=True):
        ub = m.feat.um(x, x[:,0]).float()
    groups = {}
    for b in range(4):
        a = uf[...,44*b+11:44*b+22]; z = ub[...,44*b+11:44*b+22]
        changed = a.abs() > 1e-6
        groups[str(b)] = {'fp32_changed': float(changed.float().mean()),
            'bf16_zero_given_fp32_changed': float(((z==0)&changed).sum()/changed.sum()),
            'relative_l2': float((a-z).square().sum().sqrt()/a.square().sum().sqrt())}
    output['unmix_difference_groups'] = groups

def step(amp):
    m.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
        out,_ = m(x, None)
    oo = out[...,:2].float().reshape(-1,2)
    lg = out[...,2:].float().reshape(-1,2,15)
    yy = y.reshape(-1,2); ww=w.reshape(-1,2)
    ce = sum(torch.nn.functional.cross_entropy(lg[:,k],torch.bucketize(yy[:,k].contiguous(),edges),reduction='none') for k in range(2))
    loss = wcorr_loss(oo,yy,ww)+.1*(ww*(oo-yy).square()).sum()/ww.sum()+(ce*rw.reshape(-1)).sum()/rw.sum()
    loss.backward()
    return out.detach(),loss.detach()

results = {}
for amp in [True, False]:
    for _ in range(2): step(amp)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    started=time.time()
    for _ in range(5): out,loss=step(amp)
    torch.cuda.synchronize()
    g = torch.cat([p.grad.detach().float().reshape(-1) for p in m.parameters() if p.grad is not None])
    results[amp] = (out[...,:2].float().cpu(),g.cpu())
    output['bf16' if amp else 'fp32']={'loss':float(loss),'ms_per_chunk_bs16':1000*(time.time()-started)/5,
        'max_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'max_reserved_mib':torch.cuda.max_memory_reserved()/2**20,
        'grad_norm':float(g.norm())}
of,gf=results[False]; ob,gb=results[True]
output['gradient_cosine']=float(torch.nn.functional.cosine_similarity(gf,gb,dim=0))
output['gradient_relative_l2']=float((gf-gb).norm()/gf.norm())
output['prediction_max_abs_delta']=float((of-ob).abs().max())
output['prediction_rmse']=float((of-ob).square().mean().sqrt())
print(json.dumps(output,indent=2),flush=True)
Path('/workspace/cx/handoff/nov09_pipeline/precision_probe.json').write_text(json.dumps(output,indent=2)+'\n')
