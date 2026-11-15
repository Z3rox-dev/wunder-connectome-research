"""Post-hoc readout fit on V1 SCORED rows: y ~ f_regime(p) (binned, |y|-weighted mean of y = optimal readout), scored on V2. Train-only LE8T x4."""
import numpy as np, sys
sys.path.insert(0,'/workspace/cx'); from common import splits
D='/workspace/cx/data/'
VY=np.load(D+'valid_y.npy',mmap_mode='r'); VM=np.load(D+'valid_m.npy',mmap_mode='r'); U=np.load(D+'valid_unit.npy')
reg=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
sp=splits(); v1,v2=sp['v1'],sp['v2']
P=sum(np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'][:,99:].astype(np.float32) for s in (300,400,500,600))/4
y=np.clip(np.asarray(VY)[:,99:],-2,2).astype(np.float32); m=np.asarray(VM)[:,99:]
def wp(yy,pp):
    w=np.abs(yy).astype(np.float64); s=w.sum(); my=(w*yy).sum()/s; mp=(w*pp).sum()/s
    return (w*(yy-my)*(pp-mp)).sum()/np.sqrt((w*(yy-my)**2).sum()*(w*(pp-mp)**2).sum())
def flat(ids,t,mask=True):
    mm=m[ids] if mask else ~m[ids]
    return y[ids][...,t][mm], np.clip(P[ids][...,t],-2,2)[mm], np.broadcast_to(reg[ids][:,None],mm.shape)[mm]
for t in range(2):
    ya,pa,ra=flat(v1,t); yb,pb,rb=flat(v2,t)
    yu,pu,ru=flat(v1,t,False)
    newb=pb.copy(); newb2=pb.copy()
    for g in range(4):
        qs=np.quantile(pa[ra==g],np.linspace(0,1,41)[1:-1])
        ba=np.digitize(pa[ra==g],qs); bb=np.digitize(pb[rb==g],qs); bu=np.digitize(pu[ru==g],qs)
        wa=np.abs(ya[ra==g]); wu=np.abs(yu[ru==g])
        f=np.array([ (wa[ba==k]*ya[ra==g][ba==k]).sum()/max(wa[ba==k].sum(),1e-9) for k in range(40)])
        fu=np.array([ (wu[bu==k]*yu[ru==g][bu==k]).sum()/max(wu[bu==k].sum(),1e-9) for k in range(40)])
        newb[rb==g]=f[bb]; newb2[rb==g]=fu[bb]
        if t==0: print(' regime',g,'readout from SCORED V1 rows (bin means):',np.round(f[::5],2),'\n             from UNSCORED V1 rows          :',np.round(fu[::5],2))
    print(f't{t}: V2 scored  raw {wp(yb,pb):.4f}  scored-fit readout {wp(yb,newb):.4f}  unscored-fit readout {wp(yb,newb2):.4f}')
    for g in range(4):
        k=rb==g; print(f'    r{g}: raw {wp(yb[k],pb[k]):.4f} scored-fit {wp(yb[k],newb[k]):.4f} unscored-fit {wp(yb[k],newb2[k]):.4f}')
