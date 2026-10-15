import sys, os, numpy as np, torch
from common import *
VX,VY=load('valid'); VM=np.load(D+'valid_m.npy',mmap_mode='r'); sp=splits()
names=sys.argv[1:]; res={}
Y={k:np.asarray(VY[sp[k]]) for k in ('v1','v2')}; M={k:np.asarray(VM[sp[k]]) for k in ('v1','v2')}
for n in names:
    ck=torch.load(f'runs/{n}.pt',weights_only=False); m=Net(ck['dscale'],**ck['cfg']).cuda(); m.load_state_dict(ck['sd'])
    for k in ('v1','v2'):
        f=f'/dev/shm/p_{n}_{k}.npy'
        if not os.path.exists(f): np.save(f,predict(m,VX,sp[k],bs=32).astype(np.float16))
        res[n,k]=np.load(f).astype(np.float32)
    print(n,'v1 %.4f v2 %.4f'%(score(Y['v1'],res[n,'v1'],M['v1'])[0],score(Y['v2'],res[n,'v2'],M['v2'])[0]),flush=True)
    del m; torch.cuda.empty_cache()
for j in range(2,len(names)+1):
    print('ens first',j,'v1 %.4f v2 %.4f'%tuple(score(Y[k],sum(res[n,k] for n in names[:j])/j,M[k])[0] for k in ('v1','v2')))
