import numpy as np, sys
exec(open('basis_test.py').read().split("def wp")[0])
WS=(20,100,300,1000,3000)
for h,ids in ((1,[i for i in sp['v1'] if i in rows]),(2,[i for i in sp['v2'] if i in rows])):
    for g in (3,2):
        I=[i for i in ids if reg[i]==g]; y=np.concatenate([rows[i][0] for i in I]); p=np.concatenate([rows[i][1] for i in I]); f=np.concatenate([rows[i][2] for i in I])[:,1::2]
        for t in range(2):
            w=np.abs(np.clip(y[:,t],-2,2)); A=np.c_[p[:,t],f]; c=np.linalg.lstsq(A*np.sqrt(w)[:,None],np.clip(y[:,t],-2,2)*np.sqrt(w),rcond=None)[0]
            print(f'V{h} r{g} t{t} i1 coefs per window {WS}:', np.round(c[1:]/c[0]*100,3), ' std f', np.round(f.std(0),1))
