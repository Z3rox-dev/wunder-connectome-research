"""Global-Pearson sensitivity to scaling the large-tick predictions (cached valid predictions of 4 LE8T seeds averaged)."""
import numpy as np
D='/workspace/cx/data/'
VY=np.load(D+'valid_y.npy',mmap_mode='r'); VM=np.load(D+'valid_m.npy',mmap_mode='r'); U=np.load(D+'valid_unit.npy')
reg=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
P=sum(np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'][:,99:].astype(np.float32) for s in (300,400,500,600))/4
y=np.clip(np.asarray(VY)[:,99:],-2,2).astype(np.float32); m=np.asarray(VM)[:,99:]
yy=[y[...,t][m].astype(np.float64) for t in range(2)]; pp=[np.clip(P[...,t],-2,2)[m].astype(np.float64) for t in range(2)]
rr=np.broadcast_to(reg[:,None],m.shape)[m]
def sc(c, rw=None):
    o=[]
    for t in range(2):
        p=pp[t].copy(); p[rr==3]*=c
        w=np.abs(yy[t]).copy()
        if rw is not None: w*=rw[rr]
        s=w.sum(); my=(w*yy[t]).sum()/s; mp=(w*p).sum()/s
        o.append((w*(yy[t]-my)*(p-mp)).sum()/np.sqrt((w*(yy[t]-my)**2).sum()*(w*(p-mp)**2).sum()))
    return np.mean(o)
base=sc(1)
print('valid all-seq, base',round(base,4))
for c in (.8,.9,1.1,1.2,1.3): print(' scale large',c, f'{sc(c)-base:+.5f}')
# mix closer to train (large tick weight up?) -- show regime weight shares
for g in range(4): print('regime',g,'scored-row |y| share', round(float(np.abs(yy[0][rr==g]).sum()/np.abs(yy[0]).sum()),3))
