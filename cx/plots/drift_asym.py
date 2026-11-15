"""Period drift on ALL rows >=99 (train has no mask): touch up-share (t0=0,t1<0) vs down, run up-share, per-sequence balance; train sample vs V1 vs V2 by regime."""
import numpy as np, sys
sys.path.insert(0,'/workspace/cx'); from common import *
for split in ['train','valid']:
    Y=np.load(D+f'{split}_y.npy',mmap_mode='r'); U=np.load(D+f'{split}_unit.npy')
    ids=np.arange(len(U)); rng=np.random.default_rng(0)
    if split=='train': ids=rng.choice(ids,1500,replace=False)
    groups={'valid':{'V1':splits()['v1'],'V2':splits()['v2']}}.get(split,{'train':ids})
    for g,gi in groups.items():
        for r,u in enumerate([.125,.241,.469,.657]):
            sel=[i for i in gi if abs(U[i]-u)<.01]
            if not sel: continue
            up=dn=ru=rd=0; seqbal=[]
            for i in sel:
                y=np.round(np.asarray(Y[i])[99:]/U[i]).astype(int); m=np.ones(len(y),bool)
                t0,t1=y[m,0],y[m,1]
                a=((t0==0)&(t1<0)).sum(); b=((t1==0)&(t0<0)).sum(); c=(t0>0).sum(); d=(t1>0).sum()
                up+=a; dn+=b; ru+=c; rd+=d
                if a+b+c+d>50: seqbal.append((a+c-b-d)/(a+b+c+d))
            sb=np.array(seqbal)
            print(f'{g:5s} r{r} seqs {len(sel):4d} touch up-share {up/(up+dn+1e-9):.3f}  run up-share {ru/(ru+rd+1e-9):.3f}  per-seq balance mean {sb.mean():+.3f} sd {sb.std():.3f}', flush=True)
