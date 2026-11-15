import numpy as np
from scipy.special import ndtr
np.set_printoptions(linewidth=250, precision=3, suppress=True)
X=np.load('/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w2/r3six.npy').reshape(6,20000,112); L=np.load('L0.npy')
for bi,(a,b,nm) in enumerate(((22,33,'i0 bid'),(33,44,'i0 ask'))):
    P=ndtr(X[...,a:b])*99.0; B=np.clip(np.floor(P),0,98).astype(int); dP=P[:,1:]-P[:,:-1]
    ev=(B[:,1:]==B[:,:-1]).all(-1)&(dP!=0).any(-1)
    sl=np.exp(L[bi*11:(bi+1)*11]); bb=B[:,1:][ev]; d=dP[ev]*sl[np.arange(11)[None],bb]
    u=d/np.linalg.norm(d,axis=1,keepdims=True); am=np.argmax(np.abs(u),1); u=u*np.sign(u[np.arange(len(u)),am])[:,None]
    for tol in (1e-6,1e-4,1e-2):
        cent=[]; cn=[]
        for v in u[:30000]:
            hit=False
            if cent:
                c=np.array(cent)@v; k=int(c.argmax())
                if c[k]>1-tol: cn[k]+=1; hit=True
            if not hit and len(cent)<4000: cent.append(v); cn.append(1)
        o=np.argsort(cn)[::-1]; print(f'{nm}: events {len(u)} | tol {tol:g}: clusters {len(cent)}, top counts {[cn[k] for k in o[:14]]}, coverage top11 {sum(cn[k] for k in o[:11])/min(len(u),30000):.3f}')
    A=np.array([cent[k] for k in o[:11]]).T; print('  rank of top-11 directions (sv):', np.round(np.linalg.svd(A,compute_uv=False),3))
