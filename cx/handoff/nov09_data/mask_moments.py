import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['TORCH_NT']='1'
import sys,json
sys.path.insert(0,'/workspace/cx');import numpy as np
from common import splits,wcorr_np
D='/workspace/cx/data/';Y=np.load(D+'valid_y.npy',mmap_mode='r');M=np.load(D+'valid_m.npy',mmap_mode='r');PM=np.load(D+'valid_pm_fromv2.npy',mmap_mode='r');U=np.load(D+'valid_unit.npy');R=np.argmin(abs(U[:,None]-np.array([.125,.241,.469,.657])),1)
P=np.load('/tmp/claude-0/-workspace/2873ed23-ad53-4fc5-ba56-4bb5d0505cc6/scratchpad/fresh/ens8_valid.npy',mmap_mode='r');sp=splits(); K=13
G=np.zeros((4,4,2,K,K));b=np.zeros((4,4,2,K));names=['pm','pm_floor01','true','true_floor01']
def feat(p,k):
 a=p[:,k];c=p[:,1-k];return np.c_[np.ones(len(p)),a,c,a*c,a*a,c*c,a*np.abs(a),c*np.abs(c),*[np.maximum(a-v,0) for v in [-1,-.5,0,.5,1]]]
for j,s in enumerate(sp['v1']):
 sel=np.arange(99+(j%10),20000,10); yy=np.asarray(Y[s,sel],np.float64).clip(-2,2);pp=np.asarray(P[s,sel],np.float64);pm=np.asarray(PM[s,sel],np.float64);m=np.asarray(M[s,sel],np.float64);r=R[s]
 for k in range(2):
  F=feat(pp,k)
  for wi,w0 in enumerate([pm,pm+.1,m,m+.1]):
   w=abs(yy[:,k])*w0;G[wi,r,k]+=F.T@(F*w[:,None]);b[wi,r,k]+=F.T@(w*yy[:,k])
Yv=[];Pv=[];Rv=[]
for s in sp['v2']:
 sel=np.flatnonzero(M[s]);sel=sel[sel>=99];Yv.append(np.asarray(Y[s,sel],np.float64));Pv.append(np.asarray(P[s,sel],np.float64));Rv.append(np.full(len(sel),R[s]))
Yv=np.concatenate(Yv).clip(-2,2);Pv=np.concatenate(Pv);Rv=np.concatenate(Rv)
def metric(p,sel=None):
 if sel is None:sel=np.ones(len(p),bool)
 return float(np.mean([wcorr_np(Yv[sel,k],p[sel,k]) for k in range(2)]))
res={'base':metric(Pv),'base_regime':[metric(Pv,Rv==r) for r in range(4)]}
print(json.dumps(res),flush=True)
for dim in [3,K]:
 for reg in [0,1e-4,1e-3,1e-2]:
  for wi,name in enumerate(names):
   pred=Pv.copy();coeff=[]
   for r in range(4):
    ar=Rv==r;pp=Pv[ar];cs=[]
    for k in range(2):
     gg=G[wi,r,k,:dim,:dim].copy();bb=b[wi,r,k,:dim].copy();beta0=np.zeros(dim);beta0[1]=1
     pen=np.ones(dim)*reg*gg[0,0];pen[0]*=.01;pen[1:3]*=.01;gg.flat[::dim+1]+=pen;bb+=pen*beta0
     cf=np.linalg.solve(gg,bb);pred[ar,k]=feat(pp,k)[:,:dim]@cf;cs.append(cf.tolist())
    coeff.append(cs)
   key=f'{name}_d{dim}_ridge{reg}';res[key]={'score':metric(pred),'regime':[metric(pred,Rv==r) for r in range(4)],'coef':coeff}
   print(key,res[key]['score'],res[key]['regime'],flush=True)
json.dump(res,open('/workspace/cx/handoff/nov09_data/mask_moments.json','w'),indent=2)
