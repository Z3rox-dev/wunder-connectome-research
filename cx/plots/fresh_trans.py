import numpy as np
from collections import Counter
D='/workspace/cx/data/'
X=np.load(D+'valid_x.npy',mmap_mode='r'); Y=np.load(D+'valid_y.npy',mmap_mode='r'); U=np.load(D+'valid_unit.npy')
ids=np.flatnonzero(np.abs(U-.657)<.01)[:60]
T=Counter(); T2=Counter()
for s in ids:
    a6=np.asarray(X[s,:,110],np.float32); y=np.round(np.asarray(Y[s])/U[s]).astype(int)
    ev=np.flatnonzero(a6<-5); ev=ev[ev>=1]
    lab=[tuple(np.clip(y[e],-4,3)) for e in ev]
    for i in range(len(lab)-2):
        T[(lab[i],lab[i+1])]+=1; T2[(lab[i],lab[i+1],lab[i+2])]+=1
tot=Counter()
for (a,b),v in T.items(): tot[a]+=v
for a,_ in tot.most_common(9):
    row=[(b,v/tot[a]) for (aa,b),v in T.items() if aa==a]; row.sort(key=lambda z:-z[1])
    print(a, tot[a], ' -> ', ', '.join(f'{b}:{p:.3f}' for b,p in row[:8]))
