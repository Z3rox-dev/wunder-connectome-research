"""Does the long-window cross-instrument gap (cumulative i1 vs i0 decoded moves) predict i0 labels beyond the model? Linear correction fitted on one valid half, scored on the other."""
import numpy as np, sys
sys.path.insert(0,'.'); from paths import *
P=np.load('/workspace/cx/plots/forensic_base.npy',mmap_mode='r'); Y=np.load(D+'valid_y.npy',mmap_mode='r'); M=np.load(D+'valid_m.npy',mmap_mode='r')
sp=splits(); WS=(20,100,300,1000,3000)
rows={}
for i in range(1873):
    m=np.array(M[i]); m[:99]=False; r=np.flatnonzero(m)
    if not len(r): continue
    m0,m1=paths(i)
    F=[]
    for W in WS:
        t0=np.maximum(r-W,0); F+= [m0[r]-m0[t0], m1[r]-m1[t0]]
    rows[i]=(np.asarray(Y[i][r],np.float32), np.asarray(P[i][r],np.float32), np.array(F,np.float32).T)
    if i%300==0: print('built',i,flush=True)

def wp(y,p):
    o=[]
    for t in range(2):
        Y_=np.clip(y[:,t],-2,2); P_=np.clip(p[:,t],-2,2); w=np.abs(Y_); s=w.sum(); my=(w*Y_).sum()/s; mp=(w*P_).sum()/s
        o.append((w*(Y_-my)*(P_-mp)).sum()/np.sqrt((w*(Y_-my)**2).sum()*(w*(P_-mp)**2).sum()))
    return np.mean(o)
H=[np.array([i for i in sp['v1'] if i in rows]), np.array([i for i in sp['v2'] if i in rows])]
for FS,nm in ((slice(0,None,2),'solo i0'),(slice(1,None,2),'solo i1'),(slice(None),'entrambi')):
 for h in (0,1):
     tr,te=H[h],H[1-h]
     cat=lambda ids,k: np.concatenate([rows[i][k] for i in ids])
     q=np.concatenate([np.full(len(rows[i][0]),reg[i]) for i in te]); qt=np.concatenate([np.full(len(rows[i][0]),reg[i]) for i in tr])
     yt,pt,ft=cat(tr,0),cat(tr,1),cat(tr,2)[:,FS]; ye,pe,fe=cat(te,0),cat(te,1),cat(te,2)[:,FS]
     pn=pe.copy(); out=[]
     for g in range(4):
         a=qt==g; b=q==g
         for t in range(2):
             A=np.c_[pt[a,t],ft[a]]; w=np.abs(np.clip(yt[a,t],-2,2)); c=np.linalg.lstsq(A*np.sqrt(w)[:,None],np.clip(yt[a,t],-2,2)*np.sqrt(w),rcond=None)[0]
             k=c[1:]/c[0]          # correction relative to model scale
             pn[b,t]=pe[b,t]+fe[b]@k
         out.append(f'r{g} {wp(ye[b],pn[b])-wp(ye[b],pe[b]):+.4f}')
     print(f'{nm:9s} fit V{h+1} -> test V{2-h}: global {wp(ye,pn)-wp(ye,pe):+.5f} | '+' '.join(out),flush=True)
