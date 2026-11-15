"""Independent checks of tilted-density math, zero-label CE, and decoder parity."""
import sys,json
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from train import Head,EPS,moments,moment_score
from torch.nn import functional as F

def main():
 torch.manual_seed(99);tab=np.load(HERE/'tables.npz');m1=tab['m1'];m0=tab['m0'];p=Head('ordinary',m1,m0);q=Head('tilted',m1,m0)
 h=torch.randn(10000,192);lg=torch.randn(10000,2,15)*3;r=torch.randint(4,(10000,));a=p(h,lg,r)[0];b=q(h,lg,r)[0];err=float((a-b).abs().max());assert err<1e-6
 values=np.array([-2.,-1.,0.,1.,2.]);pr=np.array([.05,.1,.6,.15,.1]);tilt=pr*np.abs(values);tilt/=tilt.sum();correct=float(tilt@values);bayes=float((pr*np.abs(values)*values).sum()/(pr*np.abs(values)).sum());wrong=float((tilt*np.abs(values)*values).sum()/(tilt*np.abs(values)).sum());assert abs(correct-bayes)<1e-15;assert abs(wrong-correct)>.01
 logits=torch.randn(4,2,15,requires_grad=True);y=torch.tensor([[0.,1.],[0.,-1.],[0.,2.],[0.,-.5]]);label=torch.ones(4,2,dtype=torch.long);ce=F.cross_entropy(logits.reshape(-1,15),label.reshape(-1),reduction='none').view(4,2);loss=(ce*y.abs()).sum();loss.backward();assert logits.grad[:,0].abs().max()==0
 assert torch.isfinite(logits.grad).all()
 # Aggregated moments match direct weighted correlation independent of row batching.
 rng=np.random.default_rng(5);yy=rng.normal(size=(4,300,2)).astype('float32');pp=rng.normal(size=yy.shape).astype('float32');w=rng.integers(0,2,size=(4,300)).astype(float)
 m=moments(yy,pp,w).sum(0)
 sys.path.insert(0,'/workspace/wnn_connectome_starterpack');from utils import weighted_pearson
 selected=w.astype(bool);direct=np.mean([weighted_pearson(yy[...,k][selected],pp[...,k][selected]) for k in range(2)]);assert abs(moment_score(m)-direct)<1e-12
 out=dict(initial_parity_max_abs=err,zero_target_ce_gradient_exactly_zero=True,finite_gradients=True,ideal_tilt_plain_mean=correct,ideal_weighted_bayes=bayes,incorrect_double_tilt=wrong,moment_official_parity_abs=float(abs(moment_score(m)-direct)))
 (HERE/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
