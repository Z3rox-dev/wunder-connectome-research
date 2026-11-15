# how do i0 events (a5 trade sentinel, a6 quote sentinel) relate to i0 block changes? -> rule to apply to i1
import numpy as np
from common import D
X=np.load(D+'train_x.npy',mmap_mode='r'); R=np.load(D+'train_seq.npy',mmap_mode='r') if False else None
S=-5.19
rng=np.random.RandomState(0); idx=np.sort(rng.choice(len(X),60,replace=False))
tot={}
for i in idx:
    x=np.asarray(X[i]).astype(np.float32)
    pc=np.r_[False,(np.diff(x[:,0:22],axis=0)!=0).any(1)]
    dpc=np.r_[False,(np.diff(x[:,44:48],axis=0)!=0).any(1)]
    dvc=np.r_[False,(np.diff(x[:,48:52],axis=0)!=0).any(1)]
    e6=x[:,110]<S; e5=x[:,109]<S
    prev_e6=np.r_[False,e6[:-1]]
    rule6=pc&~prev_e6
    # trade: dv non-default
    dvdef=np.isclose(x[:,48:52],x[:,48:52].min(0)).all(1) if False else None
    for k,v in dict(e6=e6.sum(),pc=pc.sum(),pc_and_e6=(pc&e6).sum(),rule6=rule6.sum(),rule6_and_e6=(rule6&e6).sum(),e5=e5.sum(),dvc=dvc.sum(),dvc_e5=(dvc&e5).sum(),dpc=dpc.sum(),dpc_e5=(dpc&e5).sum()).items(): tot[k]=tot.get(k,0)+int(v)
print(tot)
print('a6: recall(pc|e6) %.4f  rule6 prec %.4f rec %.4f'%(tot['pc_and_e6']/tot['e6'],tot['rule6_and_e6']/tot['rule6'],tot['rule6_and_e6']/tot['e6']))
print('a5: P(dvc|e5) %.4f P(e5|dvc) %.4f  P(dpc|e5) %.4f P(e5|dpc) %.4f'%(tot['dvc_e5']/tot['e5'],tot['dvc_e5']/tot['dvc'],tot['dpc_e5']/tot['e5'],tot['dpc_e5']/tot['dpc']))
