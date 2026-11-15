import numpy as np, sys
sys.path.insert(0,'/workspace/cx'); from common import *
X,_=load('valid'); U=np.load(D+'valid_unit.npy'); reg=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
DW=np.load(D+'dir_w.npy')[:,1]
def paths(i, XX=X, g=None):
    x=np.asarray(XX[i],np.float32); g=reg[i] if g is None else g
    ev=np.flatnonzero(x[1:,110]<-5)+1
    d0=np.zeros(len(x)); d0[ev]=np.c_[x[ev,0:22]-x[ev-1,0:22],np.ones(len(ev))]@DW[g]
    b=x[:,52:74]; ch=np.zeros(len(x),bool); ch[1:]=np.abs(np.diff(b,axis=0)).max(1)>1e-3
    tr=np.flatnonzero(ch[:-1]&ch[1:]); tr=tr[tr>0]
    d1=np.zeros(len(x)); d1[tr]=np.c_[b[tr]-b[tr-1],np.ones(len(tr))]@DW[g]
    return np.cumsum(np.round(2*d0)/2), np.cumsum(np.round(2*d1)/2)
