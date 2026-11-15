import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=250, precision=2, suppress=True)
REG=int(sys.argv[1]); NSEQ=int(sys.argv[2]); UNIT=float(sys.argv[3]); q=torch.load('/workspace/cx/runs/qtd.pt'); L=q['L'].numpy()[REG]; A=q['A'].numpy(); sl=np.exp(L); cum=np.r_[0,np.cumsum(sl)]
U=np.load('/workspace/cx/data/valid_unit.npy'); rv=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1); idx=np.flatnonzero(rv==REG)[:NSEQ]
pf=pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); VX=np.load('/workspace/cx/data/valid_x.npy',mmap_mode='r')
for bi,(a,b,nm) in enumerate(((22,33,'i0 bid'),(33,44,'i0 ask'))):
    D=[]; LV=[]; QC=[]
    for s in idx:
        t=pf.read_row_group(int(s),columns=[FEATURE_COLUMNS[c] for c in range(a,b)]); z=np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(a,b)]).astype(np.float64)
        P=ndtr(z)*99.0; B=np.clip(np.floor(P),0,98).astype(int); n=(cum[B]+(P-B)*sl[B])@A[bi]/UNIT
        x16=np.asarray(VX[s]); qc=(x16[1:,110]<-5); d=np.diff(n,axis=0); D.append(d); QC.append(qc); LV.append(n[::50])
    d=np.concatenate(D); qc=np.concatenate(QC); lv=np.concatenate(LV); ch=np.abs(d)>=0.5; row=ch.any(1)
    print(f'=== regime {REG} {nm} (unit {UNIT}): rows with a change of >=0.5 unit {row.mean():.3f}; of those at quote-change rows {(row&qc).sum()/row.sum():.3f}')
    for lab,m in (('quotes unchanged',row&~qc),('quote-change rows',row&qc)):
        k=ch[m]; print(f'  {lab}: n {m.sum()}: share of events touching each source {np.round(k.mean(0),3)} | number of sources touched 1/2/3/4+: {np.round(np.bincount(np.minimum(k.sum(1),4),minlength=5)[1:]/m.sum(),3)}')
        dd=np.abs(d[m]); print('     median |increment| in units when touched:',np.array([np.median(dd[k[:,j],j]) if k[:,j].sum()>5 else np.nan for j in range(11)]))
    print('  level (units): 1% quantile',np.round(np.quantile(lv,.01,0),0)); print('               median     ',np.round(np.median(lv,0),0)); print('               99% quantile',np.round(np.quantile(lv,.99,0),0))
    # most common joint integer patterns on quote-unchanged rows
    from collections import Counter
    m=row&~qc; r=np.round(d[m]).astype(int); c=Counter(map(tuple,r[:200000])); print('  most common increment vectors (quotes unchanged):'); [print('     ',cnt,np.array(v)) for v,cnt in c.most_common(14)]
