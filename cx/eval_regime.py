import sys, numpy as np, torch
from common import *
VX,VY=load('valid'); VM=np.load(D+'valid_m.npy',mmap_mode='r'); sp=splits(); U=np.load(D+'valid_unit.npy')
reg=float(sys.argv[1])
for n in sys.argv[2:]:
    ck=torch.load(f'runs/{n}.pt',weights_only=False); m=Net(ck['dscale'],**ck['cfg']).cuda(); m.load_state_dict(ck['sd']); r=[]
    for k in ('v1','v2'):
        idx=sp[k]; idx=idx[np.abs(U[idx]-reg)<0.03]; r.append(score(np.asarray(VY[idx]),predict(m,VX,idx,bs=32),np.asarray(VM[idx]))[0])
    print(n,'regime',reg,'v1 %.4f v2 %.4f'%tuple(r),flush=True)
