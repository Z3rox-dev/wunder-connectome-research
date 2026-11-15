import numpy as np
from collections import Counter
D='/workspace/cx/data/'
Y=np.load(D+'valid_y.npy',mmap_mode='r'); U=np.load(D+'valid_unit.npy'); M=np.load(D+'valid_m.npy',mmap_mode='r')
for u in np.unique(U):
    ids=np.flatnonzero(U==u)[:200]
    y=np.round(np.asarray(Y[ids,99:])/u).astype(int); m=np.asarray(M[ids,99:])
    ys=y[m]; n=len(ys)
    c=Counter(map(tuple,ys))
    print(f'unit {u:.3f} scored rows {n}; frac all rows scored {m.mean():.3f}')
    print('  ', ', '.join(f'{k}:{v/n:.3f}' for k,v in c.most_common(25)))
    t0=ys[:,0];t1=ys[:,1]
    print('   t0 marg', sorted(Counter(t0).items())[:20])
    print('   corr t0,t1', np.corrcoef(t0,t1)[0,1], ' P(t0>0 & t1>0)', np.mean((t0>0)&(t1>0)), 'min t0',t0.min(),'min t1',t1.min())
    print('   t0+t1 dist', sorted(Counter(t0+t1).items()))
