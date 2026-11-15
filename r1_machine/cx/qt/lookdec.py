import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=250, precision=2, suppress=True)
REG=int(sys.argv[1]); BLK=int(sys.argv[2]); a,b=((22,33),(33,44),(74,85),(85,96))[BLK]
L=np.load('Lreg.npy')[REG]; sl=np.exp(L); A=np.load(f'A_b{BLK}.npy')
U=np.load('/workspace/cx/data/valid_unit.npy'); rv=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1); s=int(np.flatnonzero(rv==REG)[5])
pf=pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); t=pf.read_row_group(s,columns=[FEATURE_COLUMNS[c] for c in range(a,b)]); z=np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(a,b)]).astype(np.float64)
P=ndtr(z)*99.0; B=np.clip(np.floor(P),0,98).astype(int)
cum=np.r_[0,np.cumsum(sl)]; u=cum[B]+(P-B)*sl[B]            # exact level decode (also across bins)
n=u@A; dn=np.diff(n,axis=0); ch=(np.abs(dn)>1e-9).any(1)
unit=np.median(np.abs(dn[ch]).max(1))
# smallest common unit guess: mode of the max-component magnitudes
v=np.abs(dn[ch]).max(1); q=np.round(np.log(v)/1e-3).astype(int); vals,c=np.unique(q,return_counts=True); top=np.exp(vals[np.argsort(c)[::-1][:5]]*1e-3); print('top magnitudes of the largest component:',np.round(top,5))
g=top.min()
for div in range(1,13):
    if np.all(np.abs(top/(top[0]/div)-np.round(top/(top[0]/div)))<0.03): g=top[0]/div
print('unit',g,' sequence',s,' rows with change',ch.sum())
print('levels (in units) at row 1000:',np.round(n[1000]/g,1))
print('level min over sequence:',np.round(n.min(0)/g,1)); print('level max:',np.round(n.max(0)/g,1))
print('first 25 increments in units:'); print(np.round(dn[ch][200:225]/g,2))
r=dn[ch]/g; near=np.abs(r-np.round(r))<0.05; print('share of components within 0.05 of an integer: per source',np.round(near.mean(0),3),' all 11 at once: %.3f'%near.all(1).mean())
nz=(np.abs(np.round(r))>=1)&near; print('events by number of nonzero integer components (0,1,2,3,4+):',np.round(np.bincount(np.minimum(nz.sum(1),4),minlength=5)/len(r),3))
