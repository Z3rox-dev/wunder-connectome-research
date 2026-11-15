"""CPU-only synthetic correctness, no V2 reads and no GPU inference."""
import json,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;sys.path[:0]=[str(P),'/workspace/cx']
from evaluate import moments,correlations,baseline,training_ids,choose,recipe
from common import wcorr_np
rng=np.random.RandomState(82713);n=2119;seq=np.repeat(np.array([3,17,52]),[700,711,708]);ids=np.unique(seq)
y=(rng.normal(size=(n,2))*2.3).astype('f');p=(.3*y+rng.normal(size=y.shape)).astype('f')
s=correlations(moments(y,p,seq,ids).sum(0));exact=np.array([wcorr_np(y[:,k],p[:,k]) for k in range(2)])
assert np.max(abs(s-exact))<1e-12
# Global aggregation invariant to row permutation.
ix=rng.permutation(n);sp=correlations(moments(y[ix],p[ix],seq[ix],ids).sum(0));assert np.max(abs(s-sp))<1e-12
fit,tune=training_ids();data=baseline('v1',tune);assert set(data['seq'])==set(tune) and not set(data['seq'])&set(fit)
base=correlations(moments(data['y'],data['base'],data['seq'],data['ids']).sum(0));choice,grid=choose(data,data['base']);assert choice['alpha']==0
result={'metric_error':float(np.max(abs(s-exact))),'permutation_error':float(np.max(abs(s-sp))),'selection_sequences':len(data['ids']),'selection_rows':len(data['seq']),'V1_static_targets':base.tolist(),'V1_static_mean':float(base.mean()),'zero_addition_wins_exact_tie':True,'V2_read':False,'GPU_inference':False}
(P/'preflight.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
