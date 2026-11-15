"""Verify exact causal replay and numerical agreement with the local official metric."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from causal_transform import CausalCalibration
from run_calibration import stats,score_stats,apply
ROOT=Path(__file__).parent
sys.path.insert(0,'/workspace/wnn_connectome_starterpack')
from utils import weighted_pearson
rng=np.random.RandomState(42)
y=rng.normal(size=(10000,2)).astype('f');p=rng.normal(size=(10000,2)).astype('f');sid=rng.randint(0,40,10000)
actual=score_stats(stats(y,p,sid).sum(0));expected=[weighted_pearson(y[:,t],p[:,t]) for t in range(2)]
metric_error=float(np.max(np.abs(actual-expected)));assert metric_error<1e-12
vx=np.load('/workspace/cx/data/valid_x.npy',mmap_mode='r');maxerr=0
for sub in ['','student']:
 d=json.load(open(ROOT/sub/'results.json'))
 for i in [0,101,1000]:
  x=np.asarray(vx[i,:500],np.float32);pr=rng.normal(size=(500,2)).astype('f');rt=CausalCalibration(ROOT/sub/'parameters_v1.json')
  out=[rt.update(xx,None if t<99 else pr[t]) for t,xx in enumerate(x)]
  delta=np.abs(np.diff(x,axis=0));d0=np.r_[0,delta[:,:22].mean(1)];d1=np.r_[0,delta[:,52:74].mean(1)];event=(x[:,110]<-5).astype(float)
  warm=np.array([np.log1p(d0[1:99].mean()),np.log1p(d1[1:99].mean()),event[:99].mean(),(delta[:98,22:44]>1e-6).mean()])
  dynamic=np.column_stack([np.log1p(lfilter([1/256],[1,-255/256],d0)),np.log1p(lfilter([1/256],[1,-255/256],d1)),lfilter([1/256],[1,-255/256],event),lfilter([1/2048],[1,-2047/2048],event)])
  F=np.column_stack([np.broadcast_to(warm,(500,4)),dynamic]).astype('f');q=apply(pr,F,np.array([rt.regime]),np.zeros(500,int),d['selected_parameters'],d['selected']['kind'])
  err=float(np.max(np.abs(q[99:]-np.array(out[99:]))));maxerr=max(maxerr,err);assert err<2e-6
  prefix=np.array(out[99:250]);rt.reset();replay=np.array([rt.update(xx,None if t<99 else pr[t]) for t,xx in enumerate(x[:250])][99:]);assert np.array_equal(prefix,replay)
report={'metric_vs_official_max_abs_error':metric_error,'causal_stream_vs_batch_max_abs_error':maxerr,'reset_prefix_replay_exact':True,'checked_sequences':[0,101,1000],'checked_rows_per_sequence':500,'ensembles':['label','student']}
(ROOT/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
