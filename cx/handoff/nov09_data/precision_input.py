import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['TORCH_NT']='1'
import sys,json
sys.path.insert(0,'/workspace/cx');sys.path.insert(0,'/workspace/wnn_connectome_starterpack')
import numpy as np,torch,pyarrow.parquet as pq
from common import Unmix
from utils import FEATURE_COLUMNS
um=Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a,b in ((22,33),(33,44),(74,85),(85,96))]).eval()
X=np.load('/workspace/cx/data/valid_x.npy',mmap_mode='r');U=np.load('/workspace/cx/data/valid_unit.npy');R=np.argmin(abs(U[:,None]-np.array([.125,.241,.469,.657])),1)
pf=pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet');out={}
with torch.no_grad():
 for r in range(4):
  sums=np.zeros((4,16),np.float64);ids=np.flatnonzero(R==r)[::max(1,(R==r).sum()//8)][:8]
  for si in ids:
   tb=pf.read_row_group(int(si),columns=FEATURE_COLUMNS,use_threads=False); x32=np.column_stack([tb[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32);x16=np.asarray(X[si],np.float32)
   assert np.array_equal(x32.astype(np.float16).astype(np.float32),x16)
   x=torch.from_numpy(x32[None]);xp=torch.cat([x[:,:1],x[:,:-1]],1);z=torch.from_numpy(x16[None]);zp=torch.cat([z[:,:1],z[:,:-1]],1)
   for bi,(i,(lo,hi),K,a,b) in enumerate(um.blocks):
    W=getattr(um,f'W{i}'); sf=um.g(i,x[...,lo:hi],K,a,b)@W.T;spf=um.g(i,xp[...,lo:hi],K,a,b)@W.T;df=(sf-spf).numpy().reshape(-1,11)
    sb=um.g(i,z[...,lo:hi],K,a,b)@W.T;spb=um.g(i,zp[...,lo:hi],K,a,b)@W.T;db=(sb-spb).numpy().reshape(-1,11)
    chg=np.any(x32[1:,lo:hi]!=x32[:-1,lo:hi],axis=-1);keep=np.r_[False,chg];df=df[keep];db=db[keep]
    absf=abs(df);absb=abs(db);domf=np.argmax(absf,axis=-1);domb=np.argmax(absb,axis=-1);ar=np.arange(len(df));zero=(absb.max(-1)==0);wrong=domf!=domb;sgn=np.sign(df[ar,domf])!=np.sign(db[ar,domb]);relative=np.linalg.norm(db-df,axis=-1)/np.maximum(np.linalg.norm(df,axis=-1),1e-9);strong=np.abs(df[ar,domf])>.05
    lost=((absb==0)&(absf!=0)).sum();nz=(absf!=0).sum();err=((df-db)**2).sum()
    sums[bi]+=[len(df),zero.sum(),wrong.sum(),sgn.sum(),(relative>1).sum(),np.minimum(relative,1e4).sum(),strong.sum(),wrong[strong].sum(),sgn[strong].sum(),np.sum(df*df),np.sum(db*db),np.sum(df*db),lost,nz,err,np.prod(df.shape)]
  stats=[]
  for bi,s in enumerate(sums):
   n=s[0];stats.append(dict(block=bi,n=int(n),zero=float(s[1]/n),dominant_changed=float(s[2]/n),sign_changed=float(s[3]/n),relative_error_gt_1=float(s[4]/n),mean_relative_error=float(s[5]/n),strong_n=int(s[6]),strong_dominant_changed=float(s[7]/max(s[6],1)),strong_sign_changed=float(s[8]/max(s[6],1)),delta_cosine=float(s[11]/np.sqrt(s[9]*s[10])),nonzero_deltas_rounded_to_zero=float(s[12]/max(s[13],1)),delta_rel_rmse=float(np.sqrt(s[14]/s[9])),delta_rmse=float(np.sqrt(s[14]/s[15]))))
  out[r]={'ids':ids.tolist(),'stats':stats};print(r,json.dumps(stats),flush=True)
json.dump(out,open('/workspace/cx/handoff/nov09_data/precision_input.json','w'),indent=2)
