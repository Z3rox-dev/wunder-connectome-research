import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=250, precision=2, suppress=True)
REG=int(sys.argv[1]); NSEQ=int(sys.argv[2]); q=torch.load('/workspace/cx/runs/qtd.pt'); L=q['L'].numpy()[REG]; A=q['A'].numpy(); sl=np.exp(L); cum=np.r_[0,np.cumsum(sl)]
U=np.load('/workspace/cx/data/valid_unit.npy'); rv=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1); idx=np.flatnonzero(rv==REG)[:NSEQ]
pf=pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); VX=np.load('/workspace/cx/data/valid_x.npy',mmap_mode='r'); VY=np.load('/workspace/cx/data/valid_y.npy',mmap_mode='r')
for bi,(a,b,nm) in enumerate(((22,33,'i0 bid'),(33,44,'i0 ask'))):
    M=np.zeros((11,11)); tot=0; allmin=[]; rng=[]; act=np.zeros(11); nrow=0; dy=[]
    for s in idx:
        t=pf.read_row_group(int(s),columns=[FEATURE_COLUMNS[c] for c in range(a,b)]); z=np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(a,b)]).astype(np.float64)
        P=ndtr(z)*99.0; B=np.clip(np.floor(P),0,98).astype(int); n=(cum[B]+(P-B)*sl[B])@A[bi]
        x16=np.asarray(VX[s]); ev=np.flatnonzero(x16[1:,110]<-5)+1           # a6 sentinel = i0 quote change at this row
        ev=ev[(ev>1)]; before=n[ev-1]; after=n[ev]; sc=np.abs(np.diff(n,axis=0)).max(0)+1e-9
        # after_j == before_k ?
        eq=(np.abs(after[:,:,None]-before[:,None,:])<1e-4*np.maximum(np.abs(before[:,None,:]),1.0)+1e-6); M+=eq.sum(0); tot+=len(ev)
        allmin.append(n.min(0)); rng.append(n.max(0)-n.min(0)); d=np.diff(n,axis=0); act+=(np.abs(d)>1e-7).sum(0); nrow+=len(d)
    print(f'=== regime {REG} {nm}: quote-change rows {tot}; matrix[j,k] = share of events where source j AFTER equals source k BEFORE (x100):'); print(np.round(100*M/tot,0))
    print('  share of rows where each source changes:',np.round(act/nrow,3))
