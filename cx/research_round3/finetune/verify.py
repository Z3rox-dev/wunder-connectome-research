"""Checks the metric, fixed splits, source identity and saved fine-tune artifacts."""
import json
from pathlib import Path
import numpy as np
import torch
from experiment import HERE, SOURCE, sha, moments, score_moments, splits, wcorr_np

p=json.loads((HERE/'protocol.json').read_text())
assert sha(SOURCE)==p['source_sha256']
assert sha(HERE/'experiment.py')==p['source_hashes'][str(HERE/'experiment.py')]
fit=np.asarray(p['fit_indices']);tune=np.asarray(p['tune_indices'])
assert len(set(fit)&set(tune))==0
assert set(fit)|set(tune)==set(splits()['v1'])
assert not (set(fit)|set(tune))&set(splits()['v2'])
rng=np.random.default_rng(2811)
y=rng.normal(size=(9,111,2));pred=rng.normal(size=y.shape)*3
mask=rng.random((9,111))>.3
a=score_moments(moments(y,pred,mask))
b=np.array([wcorr_np(y[...,k][mask],pred[...,k][mask]) for k in range(2)])
assert np.max(np.abs(a-b))<1e-12

# An anchor must not perturb the initial solution; its isolated gradient is lambda*delta.
theta=torch.tensor([.3,-.4,1.2],dtype=torch.float64,requires_grad=True)
ref=theta.detach().clone();pen=.5*.1*(theta-ref).square().sum()
g,=torch.autograd.grad(pen,theta);assert torch.equal(g,torch.zeros_like(g))
perturbed=(ref+torch.tensor([.02,-.03,.01],dtype=torch.float64)).requires_grad_()
g,=torch.autograd.grad(.5*.1*(perturbed-ref).square().sum(),perturbed)
err=float((g-.1*(perturbed-ref)).abs().max());assert err<1e-15

source=torch.load(SOURCE,map_location='cpu',weights_only=False)
records=[]
for folder in sorted(HERE.glob('lambda_*_s*')):
    m=json.loads((folder/'manifest.json').read_text())
    assert m['fit_indices']==p['fit_indices'] and m['tune_indices']==p['tune_indices']
    h=json.loads((folder/'history.json').read_text())
    for entry in h:
        assert np.isfinite(entry['mean']) and np.isfinite(entry['anchor_squared'])
    for f in sorted(folder.glob('epoch*.pt')):
        ck=torch.load(f,map_location='cpu',weights_only=False)
        assert ck['cfg']==source['cfg']
        assert all(torch.isfinite(v).all() for v in ck['sd'].values() if torch.is_floating_point(v))
        assert torch.equal(ck['sd']['m1'],source['sd']['m1'])
        assert torch.equal(ck['sd']['m0'],source['sd']['m0'])
    records.append({'folder':folder.name,'lambda':m['lambda'],'seed':m['seed'],
                    'completed_epochs':len(h)-1,'chosen':json.loads((folder/'selection.json').read_text())})
out={'source_unchanged':True,'fit_tune_v2_disjoint':True,'metric_max_error':float(np.max(np.abs(a-b))),
     'anchor_initial_gradient_zero':True,'anchor_gradient_max_error':err,
     'decoder_moments_unchanged':True,'finite_saved_parameters':True,'runs':records}
(HERE/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
