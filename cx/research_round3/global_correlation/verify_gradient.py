"""Verify exact weighted/clipped gradient identity, zero weights and partitioning."""
import json
from pathlib import Path
import torch
from global_loss import population_loss, raw_moments, MomentSketch


def direct(p,y,w):
    p=p.clamp(-2,2); s=w.sum(0)
    yc=y-(w*y).sum(0)/s; pc=p-(w*p).sum(0)/s
    return -(w*yc*pc).sum(0).div(((w*yc.square()).sum(0)*(w*pc.square()).sum(0)).sqrt()).mean()


torch.set_num_threads(1);torch.manual_seed(81104)
n=2048
x=torch.randn(n,7,dtype=torch.float64)
x[n//2:]+=2 # heterogeneous blocks: averaging chunk correlations is different
y=(torch.randn(n,2,dtype=torch.float64)+x[:,:2]*.8).clamp(-2,2)
w=y.abs()*torch.rand(n,1,dtype=torch.float64)
w[::11]=0
theta=torch.randn(7,2,dtype=torch.float64,requires_grad=True)*.4
p=x@theta
exact=raw_moments(p,y,w)/n
gd=torch.autograd.grad(direct(p,y,w),theta,retain_graph=True)[0]
gp=torch.autograd.grad(population_loss(p,y,w,exact),theta,retain_graph=True)[0]
chunked=sum(population_loss(p[i:i+137],y[i:i+137],w[i:i+137],exact)*len(p[i:i+137])/n for i in range(0,n,137))
gc=torch.autograd.grad(chunked,theta,retain_graph=True)[0]
naive=sum(direct(p[i:i+256],y[i:i+256],w[i:i+256]) for i in range(0,n,256))/(n//256)
gn=torch.autograd.grad(naive,theta,retain_graph=True)[0]
gpred=torch.autograd.grad(population_loss(p,y,w,exact),p)[0]
assert torch.max(abs(gd-gp))<1e-12
assert torch.max(abs(gd-gc))<1e-12
assert not gpred[w==0].any()
assert not gpred[p.detach().abs()>2].any()
sk=MomentSketch(exact,.01);sk.update(p,y,w)
assert torch.allclose(sk.mean_raw,exact)
result={'exact_vs_pseudo_parameter_gradient_max_abs':float((gd-gp).abs().max()),
        'exact_vs_partitioned_pseudo_gradient_max_abs':float((gd-gc).abs().max()),
        'naive_block_gradient_relative_error_fixture':float((gn-gd).norm()/gd.norm()),
        'zero_weight_gradient_zero':True,'clipped_prediction_gradient_zero':True,
        'scope':'Exact algebraic identity at frozen full-population moments; does not assert EMA is exact during SGD.'}
Path(__file__).with_name('gradient_verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
