import numpy as np
from scipy.stats import norm, skew, kurtosis
X=np.load('/workspace/cx/data/train_x.npy',mmap_mode='r')
rs=np.random.RandomState(0); ids=np.sort(rs.choice(len(X),300,replace=False))
A=np.concatenate([np.asarray(X[g,::20],dtype=np.float32) for g in ids])
np.save('/workspace/cx/eda2/f1_colonne/sample_train.npy',A)
names=[f'i0_p{k}' for k in range(22)]+[f'i0_v{k}' for k in range(22)]+[f'i0_dp{k}' for k in range(4)]+[f'i0_dv{k}' for k in range(4)]+[f'i1_p{k}' for k in range(22)]+[f'i1_v{k}' for k in range(22)]+[f'i1_dp{k}' for k in range(4)]+[f'i1_dv{k}' for k in range(4)]+[f'a{k}' for k in range(8)]
q=np.array([.01,.05,.25,.5,.75,.95,.99]); z=norm.ppf(q)
for j in range(112):
    c=A[:,j]; s=c[c>-5]
    print(f'{names[j]:7s} mean {s.mean():+.3f} sd {s.std():.3f} min {c.min():+.3f} max {c.max():+.3f} sent {np.mean(c<-5):.3f} atmax {np.mean(c>=c.max()-1e-3):.3f} atmin {np.mean(s<=s.min()+1e-3):.3f} skew {skew(s):+.2f} kurt {kurtosis(s):+.2f} q-z ' + ' '.join(f'{v:+.2f}' for v in np.quantile(s,q)-z))
