"""Numerical checks of exported readout plus prefix/reset causality."""
import json
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from causal_readout import CausalFamilyReadout
from run_conditional_ensemble import static_apply,dynamic_apply
ROOT=Path(__file__).parent;cfg=json.load(open(ROOT/'readout_v1.json'));rng=np.random.RandomState(111)
p=rng.normal(size=(400,3,2)).astype('f');ctx=rng.uniform(size=(400,3)).astype('f');reg=np.tile(np.arange(4),100);seq=np.arange(400)
b=static_apply(p,reg,seq,cfg['static']);q=dynamic_apply(p,b,ctx,reg,seq,cfg['conditional']);r=CausalFamilyReadout();single=np.array([r.readout(pp,cc,int(g)) for pp,cc,g in zip(p,ctx,reg)])
random_error=float(np.max(np.abs(q-single)));assert random_error<2e-6
fixture=np.load(ROOT/'reference_fixture.npz');single=np.array([r.readout(pp,cc,int(g)) for pp,cc,g in zip(fixture['predictions'],fixture['context'],fixture['regime'])]);fixture_error=float(np.max(np.abs(single-fixture['conditional'])));assert fixture_error<2e-6
vx=np.load('/workspace/cx/data/valid_x.npy',mmap_mode='r');stream_error=0;context_error=0
for i in [0,101,1000]:
 x=np.asarray(vx[i,:500],np.float32);p=rng.normal(size=(500,3,2)).astype('f');r.reset();stream=[r.update(xx,pp) for xx,pp in zip(x,p)]
 event=(x[:,110]<-5).astype(float);t=np.arange(500);age=t-np.maximum.accumulate(np.where(event,t,0));ctx=np.column_stack([np.log1p(age),lfilter([1/256],[1,-255/256],event),lfilter([1/2048],[1,-2047/2048],event)]).astype('f')
 batch=np.array([r.readout(pp,cc,r.regime) for pp,cc in zip(p,ctx)]);err=float(np.max(np.abs(batch[99:]-np.array(stream[99:]))));stream_error=max(err,stream_error);assert err<2e-6
 context_error=max(context_error,float(np.max(np.abs(np.array([np.log1p(r.step-r.last_event),r.ema256,r.ema2048])-ctx[-1]))))
 prefix=np.array(stream[99:250]);r.reset();replay=np.array([r.update(xx,pp) for xx,pp in zip(x[:250],p[:250])][99:]);assert np.array_equal(prefix,replay)
report={'random_four_regime_batch_vs_single_max_error':random_error,'cached_prediction_fixture_max_error':fixture_error,'stream_vs_batch_max_error':stream_error,'causal_context_max_error_float32':context_error,'prefix_reset_exact':True,'sequences':[0,101,1000],'rows_each':500}
(ROOT/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
