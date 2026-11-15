"""Metric parity, finite-window indexing, and original float32 witness check."""
import importlib.util,json,sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from audit_observability import weighted_corr, future_all_unchanged, make_splits
spec=importlib.util.spec_from_file_location('official_utils','/workspace/wnn_connectome_starterpack/utils.py')
ref=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ref;spec.loader.exec_module(ref)
rng=np.random.default_rng(42)
checks=[]
for name,y,p in [('random',rng.normal(size=10000)*4,rng.normal(size=10000)*3),('constant_prediction',np.arange(100.),np.ones(100)),('zero_targets',np.zeros(100),rng.normal(size=100)),('sparse_weight',np.r_[np.zeros(98),-3.,3.],np.arange(100.))]:
 a=weighted_corr(y,p); b=ref.weighted_pearson(y,p);assert abs(a-b)<1e-13,(name,a,b); checks.append(dict(name=name,difference=a-b))
x=rng.integers(0,2,size=(100,3));x[10:30]=1
for h in (1,10,20):
 want=np.array([np.all(x[t:t+h+1]==x[t]) for t in range(len(x)-h)])
 assert np.array_equal(future_all_unchanged(x,h),want)
ids=make_splits();assert not set(ids['v1'])&set(ids['v2'])
# Exact float32 inputs: exclude quantization as explanation for one witness.
f=pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
cols=[f'i0_{g}{j}' for g,n in [('p',22),('v',22),('dp',4),('dv',4)] for j in range(n)]
witnesses=[]
for idx in ids['v2']:
 tab=f.read_row_group(int(idx),columns=cols+['seq_ix','step_in_seq','is_scored','a6','t0','t1'])
 xx=np.column_stack([tab[c].to_numpy() for c in cols]); yy=np.column_stack([tab[c].to_numpy() for c in ['t0','t1']])
 mask=tab['is_scored'].to_numpy().copy();mask[:99]=False
 for h in (10,100):
  if any(w['horizon']==h for w in witnesses):continue
  valid=future_all_unchanged(xx,h)&mask[:-h]&(np.abs(yy[:-h])>1e-6).any(1)
  rows=np.flatnonzero(valid)
  if len(rows):
   t=int(rows[0]);witnesses.append(dict(horizon=h,row_group=int(idx),seq_ix=int(tab['seq_ix'][t].as_py()),step=t,targets=yy[t].tolist(),
      all_52_i0_columns_unchanged_in_original_float32=True,a6_quote_event_within_horizon=bool((tab['a6'].to_numpy()[t+1:t+h+1]<-5).any())))
 if len(witnesses)==2:break
out=dict(metric_parity=checks,window_indexing='passed for horizons 1,10,20',split_disjoint='passed',float32_witnesses=witnesses)
(HERE/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
