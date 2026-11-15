import numpy as np, sys
sys.path.insert(0,'/workspace/cx')
def splits():
    import importlib; from common import splits as sp; return sp()
def wc(y,p):
    y=np.clip(y,-2,2).astype(np.float64); p=np.clip(p,-2,2).astype(np.float64); w=np.abs(y); W=w.sum()
    ym=(w*y).sum()/W; pm=(w*p).sum()/W
    return (w*(y-ym)*(p-pm)).sum()/np.sqrt((w*(y-ym)**2).sum()*(w*(p-pm)**2).sum())
def score(Y,P,R=None):
    g=np.mean([wc(Y[:,k],P[:,k]) for k in range(2)])
    if R is None: return g
    return g,[np.mean([wc(Y[R==r,k],P[R==r,k]) for k in range(2)]) for r in range(4)]
def fmt(tag,Y,P,R):
    g,rr=score(Y,P,R); return '%-34s G %.5f  r0 %.4f r1 %.4f r2 %.4f r3 %.4f'%(tag,g,*rr)
def linmod(Xf,Yf,Pf,Rf,Xe,Pe,Re,ridge=1.0):
    """per regime, per target WLS: y ~ p*(a+Z b) + Z d + c. Z = rank-uniform features (fit-half quantiles)."""
    out=Pe.astype(np.float64).copy()
    for r in range(4):
        f=Rf==r; e=Re==r
        if Xf.shape[1]>0:
            qs=[np.quantile(Xf[f,j],np.linspace(0,1,101)) for j in range(Xf.shape[1])]
            Zf=np.stack([np.interp(Xf[f,j],qs[j],np.linspace(-.5,.5,101)) for j in range(Xf.shape[1])],1)
            Ze=np.stack([np.interp(Xe[e,j],qs[j],np.linspace(-.5,.5,101)) for j in range(Xf.shape[1])],1)
        else: Zf=np.zeros((f.sum(),0)); Ze=np.zeros((e.sum(),0))
        for k in range(2):
            y=np.clip(Yf[f,k],-2,2).astype(np.float64); w=np.abs(y); p=Pf[f,k].astype(np.float64)
            A=np.c_[p,p[:,None]*Zf,Zf,np.ones(len(p))]
            Aw=A*w[:,None]; G=A.T@Aw; G[np.diag_indices_from(G)]+=ridge*np.r_[0,np.ones(A.shape[1]-1)]*w.sum()*1e-4
            c=np.linalg.solve(G,Aw.T@y)
            pe=Pe[e,k].astype(np.float64); Ae=np.c_[pe,pe[:,None]*Ze,Ze,np.ones(len(pe))]
            out[e,k]=Ae@c
    return out
