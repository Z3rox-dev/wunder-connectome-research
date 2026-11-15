"""Freeze the V1 selection and assess fixed residual transfer to strong ensemble.
No V2 inputs or labels are loaded. Transfer scores remain V1 diagnostics.
"""
import hashlib,json
import numpy as np
from run import HERE,ROOT,CACHE,metric,select_data

def main():
    result=json.loads((HERE/'v1_results.json').read_text());paths=list(HERE.glob('*_target*.txt'))+list(HERE.glob('*_ridge_selected.npz'))+[HERE/'run.py',HERE/'marked_flow.py',HERE/'protocol.json']
    lock={'selection':result['selected'],'matched_gbm_control':{'kind':'ordinary','method':'lgb','rounds':100,'alpha':.25},
        'fit_status':'Keep current Train512+V1fit624 models; no refit on V1select after selecting.',
        'route':'r3 only, inferred from first99rows at inference',
        'strong_ensemble_transfer':'Exactly the same residual at the same alpha, no new weight selection.',
        'sha256':{str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        'v2_used':False}
    lockpath=HERE/'selection_lock.json'
    if not lockpath.exists():lockpath.write_text(json.dumps(lock,indent=2))
    else:assert json.loads(lockpath.read_text())==lock
    z=np.load(ROOT/'research_round2/delta_eval/baseline_v1.npz')
    key=z['seq'].astype(np.int64)*20000+z['row'];sort=np.argsort(key);key=key[sort]
    sp=np.load(CACHE/'split.npy');indices=np.flatnonzero(sp==2)
    seq=np.asarray(np.load(CACHE/'seq.npy')[indices]);rows=np.asarray(np.load(CACHE/'row.npy')[indices]);reg=np.asarray(np.load(CACHE/'regime.npy')[indices])
    yy=np.asarray(np.load(CACHE/'y.npy')[indices]).reshape(-1,2);ww=np.asarray(np.load(CACHE/'weight.npy')[indices]).reshape(-1)
    wanted=(seq[:,None]*20000+rows).ravel();take=np.searchsorted(key,wanted);assert np.array_equal(key[take],wanted)
    base=z['base'][sort[take]];assert np.max(np.abs(z['y'][sort[take]]-yy))<1e-6
    d=np.load(HERE/'v1_predictions.npz');use=np.repeat(reg==3,160);assert np.array_equal(np.repeat(seq,160)[use],d['seq'])
    b=float(metric(yy,base,ww));out={'strong_static_baseline_v1':b,'variants':{},'v2_used':False,
         'caveat':'Strong static readout fitted on allV1; this is a conditional transfer diagnostic, not untouched independent validation.'}
    for kind in ['hidden','ordinary','conditional']:
        p=base.copy();p[use]+=d[kind]-d['p'];sc=float(metric(yy,p,ww));out['variants'][kind]={'score':sc,'delta':sc-b}
    (HERE/'v1_strong_transfer.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

if __name__=='__main__':main()
