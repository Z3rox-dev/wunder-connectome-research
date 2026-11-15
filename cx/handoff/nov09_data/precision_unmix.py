import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['TORCH_NT']='1'
import sys, json
sys.path.insert(0,'/workspace/cx')
import numpy as np, torch
from common import Unmix
um=Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a,b in ((22,33),(33,44),(74,85),(85,96))]).eval()
X=np.load('/workspace/cx/data/valid_x.npy',mmap_mode='r'); U=np.load('/workspace/cx/data/valid_unit.npy'); R=np.argmin(abs(U[:,None]-np.array([.125,.241,.469,.657])),1)
out={}
with torch.no_grad():
 for r in range(4):
  sums=np.zeros((4,12),np.float64)
  for si in np.flatnonzero(R==r)[::max(1,(R==r).sum()//8)][:8]:
   x=torch.from_numpy(np.asarray(X[si:si+1],np.float32)); xp=torch.cat([x[:,:1],x[:,:-1]],1)
   for bi,(i,(lo,hi),K,a,b) in enumerate(um.blocks):
    W=getattr(um,f'W{i}'); g=um.g(i,x[...,lo:hi],K,a,b); gp=um.g(i,xp[...,lo:hi],K,a,b)
    sf=g@W.T; spf=gp@W.T; df=(sf-spf).numpy().reshape(-1,11)
    with torch.autocast('cpu',dtype=torch.bfloat16): sb=g@W.T; spb=gp@W.T
    db=(sb-spb).float().numpy().reshape(-1,11)
    chg=np.any(np.asarray(X[si,1:,lo:hi])!=np.asarray(X[si,:-1,lo:hi]),axis=-1); keep=np.r_[False,chg]
    df=df[keep];db=db[keep]; absf=np.abs(df); absb=np.abs(db)
    domf=np.argmax(absf,axis=-1);domb=np.argmax(absb,axis=-1); ar=np.arange(len(df))
    zero=(absb.max(-1)==0); wrong=domf!=domb; sgn=np.sign(df[ar,domf])!=np.sign(db[ar,domb]); relative=np.linalg.norm(db-df,axis=-1)/np.maximum(np.linalg.norm(df,axis=-1),1e-9)
    strong=np.abs(df[ar,domf])>.05
    sums[bi]+=[len(df),zero.sum(),wrong.sum(),sgn.sum(),(relative>1).sum(),np.minimum(relative,1e4).sum(),strong.sum(),wrong[strong].sum(),sgn[strong].sum(),np.sum(df*df),np.sum(db*db),np.sum(df*db)]
  stats=[]
  for bi,s in enumerate(sums):
   n=s[0]; stats.append(dict(block=bi,n=int(n),zero=float(s[1]/n),dominant_changed=float(s[2]/n),sign_changed=float(s[3]/n),relative_error_gt_1=float(s[4]/n),mean_relative_error=float(s[5]/n),strong_n=int(s[6]),strong_dominant_changed=float(s[7]/max(s[6],1)),strong_sign_changed=float(s[8]/max(s[6],1)),delta_cosine=float(s[11]/np.sqrt(s[9]*s[10]))))
  out[r]=stats;print(r,json.dumps(stats),flush=True)
json.dump(out,open('/workspace/cx/handoff/nov09_data/precision_unmix.json','w'),indent=2)
