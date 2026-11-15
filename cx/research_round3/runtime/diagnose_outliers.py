"""Bounded diagnosis after the strict parity check failed.
Reads four Train target prefixes only for descriptive input-period score checks.
No threshold relaxation, parameter changes, kernel edits, or V2 access.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT']:os.environ[k]='1'
os.environ['CX_FASTSCAN']='0'
import json,sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'combo_s81103_epoch3'
sys.path.insert(0,str(ROOT));from common import Net

def scores(y,p,extra):
    y=np.clip(y.astype(np.float64),-2,2).reshape(-1,2);p=np.clip(p.astype(np.float64),-2,2).reshape(-1,2)
    w=np.abs(y)*extra.reshape(-1,1);s=w.sum(0);my=(w*y).sum(0)/s;mp=(w*p).sum(0)/s
    return ((w*(y-my)*(p-mp)).sum(0)/np.sqrt((w*(y-my)**2).sum(0)*(w*(p-mp)**2).sum(0))).tolist()

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    z=np.load(OUT/'parity_predictions.npz');x=np.asarray(np.load(ROOT/'data/train_x.npy',mmap_mode='r')[:4,:1000],np.float32)
    y=np.asarray(np.load(ROOT/'data/train_y.npy',mmap_mode='r')[:4,99:1000],np.float32);pm=np.asarray(np.load(ROOT/'data/train_pm.npy',mmap_mode='r')[:4,99:1000],np.float64)
    result={'scope':'Descriptive same-period Train0..3 prefixes. No true Train mask; NOT held-out or official competition score.',
            'train_target_prefixes_read':True,'v2_read':False,'weights_or_kernel_changed':False,'error_distribution':{},'scores':{},'fixed_feature_replay':{}}
    protocol=json.loads((OUT/'protocol.json').read_text())
    for name,path in protocol['paths'].items():
        for part,s in [('warmup',slice(0,99)),('postwarmup',slice(99,1000))]:
            d=np.abs(z[name+'_c'][:,s]-z[name+'_torch'][:,s]);result['error_distribution'][name+'_'+part]={'max_abs':float(d.max()),'p99':float(np.quantile(d,.99)),'p999':float(np.quantile(d,.999)),'over_0_01_rows':int((d.max(-1)>.01).sum()),'over_0_001_rows':int((d.max(-1)>.001).sum())}
        for weighting,w in [('uniform',np.ones(pm.shape)),('train_pm',pm)]:
            result['scores'][name+'_'+weighting]={kind:scores(y,z[name+'_'+kind][:,99:],w) for kind in ['torch','c']}
        ck=torch.load(path,map_location='cpu',weights_only=False);model=Net(ck['dscale'],**ck['cfg']).eval();model.load_state_dict(ck['sd'])
        with torch.inference_mode():
            fixed=model.feat(torch.from_numpy(x),None).clone();original_forward=model.feat.forward
            model.feat.forward=lambda xx,prev=None:fixed
            full=model(torch.from_numpy(x),None)[0][...,:2].numpy().copy();stream=[]
            for i,seq in enumerate(x):
                state=None;parts=[]
                for t,row in enumerate(seq):
                    model.feat.forward=lambda xx,prev=None,i=i,t=t:fixed[i:i+1,t:t+1]
                    p,state=model(torch.from_numpy(row[None,None]),state);parts.append(p[0,0,:2].numpy().copy())
                stream.append(np.stack(parts))
            model.feat.forward=original_forward
        d=full-np.stack(stream);result['fixed_feature_replay'][name]={'max_abs':float(np.max(np.abs(d))),'rmse':float(np.sqrt(np.mean(d*d))),'scope':'Identical precomputed full-batch features fed to batch and row recurrence; weights unchanged, diagnostic execution only.'}
    for weighting in ['uniform','train_pm']:
        result['scores']['candidate_minus_source_'+weighting]={kind:float(np.mean(result['scores']['candidate_'+weighting][kind])-np.mean(result['scores']['source_'+weighting][kind])) for kind in ['torch','c']}
    result['cause_evidence']='Earlier direct Feat comparison found identical raw/difference blocks but Unmix differences up to1 in hard signedonehot features, including component switches. Fixed-feature replay isolates downstream batch-vs-row numerical error.'
    (OUT/'diagnostic_score_and_replay.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
