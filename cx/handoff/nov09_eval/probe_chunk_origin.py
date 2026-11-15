"""Trace the first numerical divergence for two causal chunk sizes."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):
    os.environ[key]='1'
import json
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path('/workspace/cx')
sys.path[:0]=[str(ROOT),str(ROOT/'handoff/nov09_pipeline')]
import common
from precision import install_precision
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
common.FASTSCAN[0]=True
ck=torch.load(ROOT/'runs/LE8T_s300.pt',map_location='cpu',weights_only=False)
model=common.Net(ck['dscale'],**ck['cfg']).cuda().eval()
model.load_state_dict(ck['sd'])
ids=np.array([0,2,1,3])
x=torch.from_numpy(np.array(np.load(ROOT/'data/valid_x.npy',mmap_mode='r')[ids,:5000])).cuda().float()
report={}
captures={}

def hook(name):
    def save(module,args,out):
        if name not in captures:
            while isinstance(out,tuple):out=out[0]
            if torch.is_tensor(out) and out.ndim>=3:
                captures[name]=out[:,:1000].detach().float().cpu().numpy()
    return save
hooks=[]
for name,module in model.named_modules():
    if name and (name in ('feat.um','feat','sside_lin','hier_lin','rnn','head') or name.startswith('rnn.')):
        hooks.append(module.register_forward_hook(hook(name)))

def diff(a,b):
    d=a.astype(np.float64)-b
    return dict(rmse=float(np.sqrt(np.mean(d*d))),max_abs=float(abs(d).max()),unequal=float(np.mean(a!=b)))

with torch.no_grad():
    for mode,amp in [('control',True),('frontend',True),('full',False)]:
        install_precision(mode,amp)
        saved={};outputs={}
        for chunk in (1000,5000):
            captures={};st=None;parts=[]
            for start in range(0,5000,chunk):
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
                    p,st=model(x[:,start:start+chunk],st)
                parts.append(p[...,:2].float())
            outputs[chunk]=torch.cat(parts,1).cpu().numpy()
            saved[chunk]=captures
        report[mode]=dict(output_all5000=diff(outputs[1000],outputs[5000]),
                         output_first1000=diff(outputs[1000][:,:1000],outputs[5000][:,:1000]),
                         first_chunk_modules={name:diff(saved[1000][name],saved[5000][name]) for name in saved[1000]})
        print(mode,json.dumps(report[mode]),flush=True)
for h in hooks:h.remove()
(ROOT/'handoff/nov09_eval/chunk_origin.json').write_text(json.dumps(report,indent=2)+'\n')
