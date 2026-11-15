"""Compare completed paired pilots on the same V1 selection sequences. Never reads V2."""
from pathlib import Path
import hashlib,json,numpy as np
HERE=Path(__file__).resolve().parent
CTRL=HERE.parent/'delta/mingru_n1024_s61103';NEW=HERE/'tilted_n1024_s61103'

def score(stats):
    w,sy,sp,syy,spp,syp=stats.sum(0).T
    cov=syp-sy*sp/w
    return cov/np.sqrt(np.maximum(syy-sy*sy/w,1e-30)*np.maximum(spp-sp*sp/w,1e-30))

def main():
    a=json.loads((CTRL/'manifest.json').read_text());b=json.loads((NEW/'manifest.json').read_text())
    assert a['fit_indices']==b['fit_indices'] and a['v1_selection_indices']==b['v1_selection_indices']
    h0=json.loads((CTRL/'history.json').read_text());h1=json.loads((NEW/'history.json').read_text())
    assert len(h0)==len(h1)==3
    x=np.load(CTRL/'v1_best_moments.npy');y=np.load(NEW/'v1_best_moments.npy')
    assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    rng=np.random.RandomState(61103);d=[]
    for i in range(2000):
        idx=rng.randint(len(x),size=len(x));d.append(float(score(y[idx]).mean()-score(x[idx]).mean()))
    ix=np.array(a['v1_selection_indices']);u=np.load('/workspace/cx/data/valid_unit.npy');r=np.abs(u[ix,None]-np.array([.125,.241,.469,.657])).argmin(1)
    out={'experiment':'end-to-end per-target|y| tiltedCE+plainmean Bayes decoder; matched existing minGRU pilot',
         'ntrain':len(a['fit_indices']),'nV1':len(x),'epochs':3,'seed':61103,'V2_evaluated':False,
         'identical_train_and_selection_sequences':True,'same_schedule':True,
         'control_best':float(score(x).mean()),'tilted_best':float(score(y).mean()),
         'delta':float(score(y).mean()-score(x).mean()),'paired_sequence_bootstrap95':np.quantile(d,[.025,.975]).tolist(),
         'per_epoch':[{'epoch':i+1,'ordinary':h0[i]['mean'],'tilted':h1[i]['mean'],'delta':h1[i]['mean']-h0[i]['mean']} for i in range(3)],
         'regimes':{str(k):{'ordinary':float(score(x[r==k]).mean()),'tilted':float(score(y[r==k]).mean()),'delta':float(score(y[r==k]).mean()-score(x[r==k]).mean()),'nseq':int((r==k).sum())} for k in range(4)},
         'initialization_check':json.loads((NEW/'initialization_check.json').read_text()),'tilted_seconds':h1[-1]['seconds'],
         'limitation':'Single-seed1024seq3epoch pilot; V1 used for checkpoint selection, so CI is descriptive not independent confirmation; AdamW applied in shifted-logit coordinates.',
         'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'train_tilted.py',Path(__file__)]}}
    (HERE/'comparison.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
