"""Build only completed IL checkpoint caches; intentionally no partial scores."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):
    os.environ[key]='1'
import argparse
import datetime
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path('/workspace/cx');OUT=ROOT/'handoff/nov09/results'
sys.path[:0]=[str(ROOT/'handoff/nov09_pipeline'),str(ROOT/'handoff/nov09_eval')]
from evaluate_precision import checkpoint_prediction
from cache_guard_proposal import expected_provenance,validate_cache,write_provenance,fingerprint

ap=argparse.ArgumentParser()
ap.add_argument('--models',nargs='+',required=True)
ap.add_argument('--report',default='interleave_partial_cache_build.json')
a=ap.parse_args()
m=np.load(ROOT/'data/valid_m.npy',mmap_mode='r')
offsets=np.load(OUT/'valid_scored_layout.npz')['offsets']
report=dict(state='building',models=a.models,bs=4,chunk=1000,caches={},
            note='Cache preparation only. No conclusion or model ranking from an incomplete ensemble.')
report_path=OUT/a.report
def save():
    partial=Path(str(report_path)+'.partial')
    partial.write_text(json.dumps(report,indent=2)+'\n');partial.replace(report_path)
save()
for name in a.models:
    assert name.startswith('N9IL_s'),name
    status=json.loads((OUT/f'{name}.status.json').read_text())
    assert status['state']=='complete' and status.get('exit_code')==0,(name,status['state'])
    for variant in ('own','export'):
        f=OUT/f'{name}.{variant}.scored.npy'
        expected=expected_provenance(ROOT,name,variant,4,1000,offsets)
        start=time.monotonic()
        if f.exists():
            p=validate_cache(f,expected)
        else:
            p=checkpoint_prediction(OUT,m,offsets,name,variant,True,4,1000)
            assert expected==expected_provenance(ROOT,name,variant,4,1000,offsets),'Source changed during inference'
            provenance={**expected, 'created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'checkpoint':str(ROOT/'runs'/f'{name}.pt'),
                'evaluator_sha256':fingerprint(ROOT/'handoff/nov09_pipeline/evaluate_precision.py'),
                'training_completed_at_utc':status['end']}
            write_provenance(f,provenance)
            validate_cache(f,expected)
        lo=float('inf');hi=-float('inf')
        for begin in range(0,len(p),100000):
            block=np.asarray(p[begin:begin+100000])
            assert np.isfinite(block).all(),name
            lo=min(lo,float(block.min()));hi=max(hi,float(block.max()))
        report['caches'][name+'.'+variant]=dict(path=str(f),shape=list(p.shape),
            dtype=str(p.dtype),all_finite=True,min=lo,max=hi,seconds=time.monotonic()-start,
            provenance=str(f)+'.provenance.json')
        save();print('CACHE_COMPLETE',name,variant,flush=True)
report['state']='complete';report['completed_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
save();print('REPORT',report_path,flush=True)
