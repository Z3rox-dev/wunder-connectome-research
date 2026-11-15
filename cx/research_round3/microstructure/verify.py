import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='2'
import json,sys,hashlib
from pathlib import Path
import numpy as np
from marked_flow import batch_features,MarkedFlow
from run import metric,HERE,ROOT,CACHE

def main():
    import torch
    scale=np.asarray(torch.load(ROOT/'runs/LE8TM_s700_last.pt',map_location='cpu',weights_only=False)['dscale'],np.float32)
    x=np.load(ROOT/'data/valid_x.npy',mmap_mode='r');sp=np.load(CACHE/'split.npy');reg=np.load(CACHE/'regime.npy');sid=np.load(CACHE/'seq.npy')
    ids=sid[(sp==2)&(reg==3)][:3];errors=[];future_errors=[];reset_errors=[];sum_errors=[]
    for i in ids:
        a=np.asarray(x[i,:2200],np.float32);u,c=batch_features(a,scale);stream=MarkedFlow(scale)
        actual=[stream.update(row) for row in a];su=np.stack([z[0] for z in actual]);sc=np.stack([z[1] for z in actual])
        errors.append(max(float(np.max(np.abs(su-u))),float(np.max(np.abs(sc-c)))))
        changed=a.copy();changed[1000:]=np.random.default_rng(int(i)).normal(size=changed[1000:].shape)
        pu,pc=batch_features(changed,scale);future_errors.append(max(float(np.max(np.abs(pu[:1000]-u[:1000]))),float(np.max(np.abs(pc[:1000]-c[:1000])))))
        stream.reset();again=[stream.update(row) for row in a[:500]]
        reset_errors.append(max(float(np.max(np.abs(np.stack([z[0] for z in again])-su[:500]))),float(np.max(np.abs(np.stack([z[1] for z in again])-sc[:500])))))
        # Sum of categories recovers the ordinary marked flow, same time constants.
        collapsed=c[:,14:].reshape(len(a),3,2,4,8).sum(3).reshape(len(a),-1)
        sum_errors.append(float(np.max(np.abs(collapsed-u[:,14:]))))
    sys.path.insert(0,str(ROOT));from common import wcorr_np
    rng=np.random.default_rng(73103);y=rng.normal(size=(1000,2)).astype(np.float32);p=rng.normal(size=(1000,2)).astype(np.float32)
    direct=np.mean([wcorr_np(y[:,k],p[:,k]) for k in range(2)])
    err=abs(float(direct)-float(metric(y,p,np.ones(len(y)))))
    out={'max_batch_stream_error':max(errors),'future_perturbation_prefix_error':max(future_errors),'reset_error':max(reset_errors),'conditional_sum_recovers_ordinary_error':max(sum_errors),'official_metric_error':err,'real_sequences_tested':ids.tolist(),'rows_each':2200,'v2_loaded':False,
         'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'marked_flow.py',HERE/'run.py',Path(__file__)]}}
    assert max(errors)<1e-6 and max(future_errors)==0 and max(reset_errors)==0 and max(sum_errors)<1e-6 and err<1e-12
    (HERE/'verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

if __name__=='__main__':main()
