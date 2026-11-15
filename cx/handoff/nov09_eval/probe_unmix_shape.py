"""Locate shape-dependent arithmetic inside Unmix on four fixed sequences."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):
    os.environ[key]='1'
import json
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path('/workspace/cx');sys.path.insert(0,str(ROOT))
import common
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
ck=torch.load(ROOT/'runs/LE8T_s300.pt',map_location='cpu',weights_only=False)
model=common.Net(ck['dscale'],**ck['cfg']).cuda().eval();model.load_state_dict(ck['sd'])
um=model.feat.um
x=torch.from_numpy(np.array(np.load(ROOT/'data/valid_x.npy',mmap_mode='r')[[0,2,1,3],:5000])).cuda().float()
report={}
def stats(a,b):
    d=(a-b).float()
    return dict(rmse=float(d.square().mean().sqrt()),max_abs=float(d.abs().max()),unequal=float((a!=b).float().mean()))
with torch.no_grad():
    for amp in (True,False):
        cases={}
        for chunk in (1000,5000):
            xx=x[:,:chunk];xp=torch.cat([x[:,:1],xx[:,:-1]],1);saved=[]
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
                for i,(lo,hi),K,a,b in um.blocks:
                    g=um.g(i,xx[...,lo:hi].float(),K,a,b)
                    gp=um.g(i,xp[...,lo:hi].float(),K,a,b)
                    s=g@getattr(um,f'W{i}').T;sp=gp@getattr(um,f'W{i}').T
                    ds=s-sp;mx,am=ds.abs().max(-1,keepdim=True)
                    oh=torch.zeros_like(ds).scatter_(-1,am,1.)*(ds.abs()>=mx)*(mx>1e-4)*torch.sign(ds)
                    saved.append({k:v[:,:1000].float() for k,v in dict(g=g,s=s,sp=sp,ds=ds,oh=oh).items()})
            cases[chunk]=saved
        report['bf16' if amp else 'fp32']=[{k:stats(cases[1000][i][k],cases[5000][i][k]) for k in cases[1000][i]} for i in range(4)]
print(json.dumps(report,indent=2),flush=True)
(ROOT/'handoff/nov09_eval/unmix_shape.json').write_text(json.dumps(report,indent=2)+'\n')
