"""CPU-only locked V1 gate for all eight final adaptation checkpoints."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
ROOT=Path('/workspace/cx');HERE=Path(__file__).resolve().parent
BASE=ROOT/'handoff/nov09/results';OUT=HERE/'results'
sys.path.insert(0,str(ROOT/'handoff/nov09_pipeline'))
from evaluate_precision import moments,score_moments,bootstrap_delta

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def select_rows(array,offsets,ids):
    return np.concatenate([array[offsets[i]:offsets[i+1]] for i in ids],axis=0)

def parent(seed,offsets,ids):
    name=f'LE8T_s{seed}';path=BASE/(name+'.own.scored.npy')
    p=json.loads(Path(str(path)+'.provenance.json').read_text())
    checks=dict(name=name,variant='own',bs=4,chunk=1000,precision_mode='control',
        eval_amp=True,fastscan=True,tf32=False,input_dtype='float16',prediction_dtype='float32',
        checkpoint_sha256=digest(ROOT/'runs'/(name+'.pt')),
        offsets_sha256=hashlib.sha256(np.asarray(offsets,dtype=np.int64).tobytes()).hexdigest(),
        shape=[int(offsets[-1]),2])
    assert all(p.get(k)==v for k,v in checks.items()),(name,'parent provenance mismatch')
    arr=np.load(path,mmap_mode='r');assert arr.shape==tuple(checks['shape']) and arr.dtype==np.float32
    return select_rows(arr,offsets,ids)

def child(gradient,seed,ids,shape):
    name=f'LITRP{gradient}_s{seed}';path=OUT/(name+'.v1.scored.npy')
    status=json.loads((OUT/(name+'.status.json')).read_text())
    assert status['state']=='complete' and status['exit_code']==0,name
    p=json.loads(Path(str(path)+'.provenance.json').read_text())
    checks=dict(name=name,split='V1',sequence_ids=ids.tolist(),scored_shape=list(shape),
        amp=True,bs=4,chunk=1000,warmup=99,fastscan=True,tf32=False,input_dtype='float16',
        cuda_graph_pools='private_per_first_continuing',
        replay_gradient=bool(gradient),checkpoint_sha256=digest(ROOT/'runs'/(name+'_last.pt')))
    assert all(p.get(k)==v for k,v in checks.items()),(name,'child provenance mismatch')
    arr=np.load(path,mmap_mode='r');assert arr.shape==shape and arr.dtype==np.float32
    return arr

def self_test():
    offsets=np.array([0,3,3,5,9]);a=np.arange(18).reshape(9,2)
    ids=np.array([0,2,3]);expected=np.concatenate((a[:3],a[3:5],a[5:9]))
    assert np.array_equal(select_rows(a,offsets,ids),expected)
    y=np.array([[-1,.2],[.4,-.5],[1.2,.3],[-.7,-.1],[.1,.6]],np.float64)
    p=y+np.array([[.1,-.2],[-.1,.1],[.1,.3],[.2,-.1],[-.2,.2]])
    mm=moments(y,p,np.array([0,2,5]))
    direct=[]
    for k in range(2):
        w=np.abs(y[:,k]);yc=y[:,k]-np.sum(w*y[:,k])/w.sum()
        pc=p[:,k]-np.sum(w*p[:,k])/w.sum()
        direct.append(np.sum(w*yc*pc)/np.sqrt(np.sum(w*yc*yc)*np.sum(w*pc*pc)))
    assert abs(float(score_moments(mm.sum(0)))-np.mean(direct))<1e-14
    print('REPLAY_SCREEN_CPU_SELF_TEST_OK')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--bootstrap',type=int,default=2000);args=ap.parse_args()
    if args.self_test:self_test();return
    layout=np.load(BASE/'valid_scored_layout.npz');offsets=layout['offsets']
    ids=np.flatnonzero(layout['v1']);assert len(ids)==936
    selected_offsets=np.concatenate([[0],np.cumsum(np.diff(offsets)[ids])])
    y=select_rows(np.load(BASE/'valid_scored_y.npy',mmap_mode='r'),offsets,ids)
    shape=y.shape;ensembles={};scores={};single_deltas=[]
    for group in ('parent','control','gradient'):
        ensemble=np.zeros(shape,np.float32);scores[group]={}
        for seed in (300,400,500,600):
            p=parent(seed,offsets,ids) if group=='parent' else child(int(group=='gradient'),seed,ids,shape)
            scores[group][str(seed)]=float(score_moments(moments(y,p,selected_offsets).sum(0)))
            ensemble+=np.asarray(p,dtype=np.float32)*.25
        ensembles[group]=moments(y,ensemble,selected_offsets)
    ens={k:float(score_moments(v.sum(0))) for k,v in ensembles.items()}
    single_deltas=[scores['gradient'][str(s)]-scores['control'][str(s)] for s in (300,400,500,600)]
    gate=dict(at_least_3_of_4_positive=sum(x>0 for x in single_deltas)>=3,
        mean_delta_at_least_0003=float(np.mean(single_deltas))>=.0003,
        ensemble_delta_at_least_0003=ens['gradient']-ens['control']>=.0003,
        no_ensemble_degradation_vs_parent=ens['gradient']>=ens['parent'])
    report=dict(status='complete',split='V1 only',seeds=[300,400,500,600],single_scores=scores,
        single_deltas=single_deltas,mean_single_delta=float(np.mean(single_deltas)),
        ensemble_scores=ens,gate_components=gate,gate_passed=all(gate.values()),
        ensemble_gradient_vs_control=bootstrap_delta(ensembles['gradient'],ensembles['control'],reps=args.bootstrap,seed=911109),
        ensemble_gradient_vs_parent=bootstrap_delta(ensembles['gradient'],ensembles['parent'],reps=args.bootstrap,seed=911109),
        caveats=['Adaptation of trained parents; null does not exclude from-scratch benefit.',
                 'V1 is selection and historically reused; bootstrap conditional on this protocol.',
                 'Parent caches retain recorded pre-AMP-fix source provenance; default BF16 behavior was verified unchanged.',
                 'No V2 scores used or produced.'])
    (OUT/'screen_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
