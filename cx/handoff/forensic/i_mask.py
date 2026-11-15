import numpy as np
from sklearn.metrics import roc_auc_score
D='/workspace/cx/data/'
VM=np.load(D+'valid_m.npy',mmap_mode='r'); PM=np.load(D+'valid_pm_fromv2.npy',mmap_mode='r'); print(PM.shape,PM.dtype)
A=np.load('valid_a.npy',mmap_mode='r'); VX=np.load(D+'valid_x.npy',mmap_mode='r')
U=np.load(D+'valid_unit.npy'); R=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
ids=np.arange(1,1873,6)
m=np.asarray(VM[ids])[:,99:].ravel(); pm=np.asarray(PM[ids])[:,99:].astype(np.float32).ravel()
print('mask density',m.mean(),'AUC pm',roc_auc_score(m,pm))
# spacing between scored rows
for s in ids[:6]:
    mm=np.asarray(VM[s]); f=np.flatnonzero(mm); g=np.diff(f)
    print('seq',s,'R',R[s],'n',len(f),'first',f[:3],'gaps q',np.quantile(g,[0,.1,.5,.9,1]) if len(g) else None, 'frac gap==1 %.3f'%((g==1).mean() if len(g) else 0))
